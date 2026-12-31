from __future__ import annotations

import os
from threading import Lock
from typing import Any, cast

from langchain_community.vectorstores import OpenSearchVectorSearch
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_community.storage import RedisStore

from app.auth import owner_filter
from app.config import OPENSEARCH_URL, OPENSEARCH_USER, OPENSEARCH_PASSWORD, COLLECTION_NAME, OPENAI_API_KEY, REDIS_URL, RETRIEVAL_MODE, RERANK_ENABLED, RERANK_POOL
from app import tracing, evaluation_budget, reranker


_lock = Lock()
_store: OpenSearchVectorSearch | None = None

# Most chunks one document may add. The library's default of 500 rejects long documents.
MAX_CHUNKS_PER_DOCUMENT = 2000


def get_embeddings() -> OpenAIEmbeddings:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set")
    
    guarded = evaluation_budget.runtime() is not None
    underlying = OpenAIEmbeddings(model = "text-embedding-3-small",
                                  **({"max_retries": 0, "request_timeout": 30} if guarded else {}))
    store = RedisStore(redis_url = REDIS_URL)
    if tracing.settings() is not None:
        underlying.client = tracing.EmbeddingClientTrace(underlying.client)
        store = tracing.EmbeddingStoreTrace(store)
    return CacheBackedEmbeddings.from_bytes_store(underlying, store, namespace = "text-embedding-3-small")


def get_vector_store() -> OpenSearchVectorSearch:
    global _store
    with _lock:
        if _store is None:
            _store = OpenSearchVectorSearch(
                opensearch_url=OPENSEARCH_URL,
                index_name=COLLECTION_NAME,
                embedding_function=get_embeddings(),
                http_auth=(OPENSEARCH_USER, OPENSEARCH_PASSWORD),
                use_ssl=OPENSEARCH_URL.lower().startswith("https://"),
                verify_certs=True,
                pool_maxsize=10,  # keep connections for parallel sub-question searches
                engine="faiss",
                bulk_size=MAX_CHUNKS_PER_DOCUMENT,
            )
        return _store


def get_store_stats(*, owner_id: str, source: str | None = None, limit: int = 5) -> dict:
    store = get_vector_store()
    client = store.client
    count = client.count(index=COLLECTION_NAME, body={"query": owner_filter(owner_id)})["count"]

    query: dict[str, Any] = {"query": {"bool": {"filter": [owner_filter(owner_id)]}}, "size": limit}
    if source:
        query["query"]["bool"]["must"] = [{"match": {"metadata.source": source}}]

    result = client.search(index=COLLECTION_NAME, body=query)
    hits = result["hits"]["hits"]

    sources: dict[str, int] = {}
    samples: list[dict] = []
    for hit in hits:
        meta = hit["_source"].get("metadata", {})
        src = str(meta.get("source") or "(none)")
        sources[src] = sources.get(src, 0) + 1
        text = hit["_source"].get("text", "")
        preview = text[:200] + "..." if len(text) > 200 else text
        samples.append({
            "id": hit["_id"],
            "source": meta.get("source"),
            "chunk_index": meta.get("chunk_index"),
            "preview": preview,
        })

    return {
        "collection": COLLECTION_NAME,
        "persist_dir": OPENSEARCH_URL,
        "count": count,
        "sources": sources,
        "samples": samples,
    }


def hybrid_search(query: str, k: int = 10, fetch_k: int | None = None, *, owner_id: str) -> list[Document]:
    """Configured retrieval entrypoint; historical name retained for callers."""
    if RETRIEVAL_MODE == "dense":
        return dense_search(query, k=k, owner_id=owner_id)
    if RERANK_ENABLED and k < RERANK_POOL:
        pool = _hybrid_pool(query, RERANK_POOL, fetch_k, owner_id=owner_id)
        return _rerank(query, pool, k)
    return _hybrid_pool(query, k, fetch_k, owner_id=owner_id)


def _rerank(query: str, pool: list[Document], k: int) -> list[Document]:
    """Keep the k best of the pool. If the reranker is unavailable, fall back to the search order."""
    if len(pool) <= 1:
        return pool[:k]
    try:
        order = reranker.order(query, [d.page_content for d in pool])
    except Exception as exc:
        if isinstance(exc, tracing.TraceWriteError):
            raise
        print(f"DEBUG: reranker failed, using search order: {exc}", flush=True)
        tracing.record("retrieval.rerank", fallback=True, error=tracing.error_info(exc), pool=len(pool), k=k)
        return pool[:k]
    result = [pool[i] for i in order[:k]]
    if tracing.active():
        tracing.record("retrieval.rerank", fallback=False, pool=len(pool), k=k, order=order[:k])
    return result


def _hybrid_pool(query: str, k: int, fetch_k: int | None, *, owner_id: str) -> list[Document]:
    store = get_vector_store()
    fetch_k = fetch_k or k * 3
    scope = owner_filter(owner_id)
    if tracing.active():
        ranked = store.similarity_search_with_score(query, k=fetch_k, efficient_filter=scope)
        vec_docs = [d for d, _ in ranked]
        tracing.record("retrieval.branch", method="dense", score_type="opensearch_raw_score", index=COLLECTION_NAME,
                       results=[{**tracing.document_record(d, index=COLLECTION_NAME), "rank": i, "score": score}
                                for i, (d, score) in enumerate(ranked, 1)])
    else:
        vec_docs = store.similarity_search(query, k=fetch_k, efficient_filter=scope)
    bm25_error = None
    try:
        resp = store.client.search(
            index=COLLECTION_NAME,
            body={"size": fetch_k, "_source": ["text", "metadata"],
                  "query": {"bool": {"filter": [scope], "must": [{"multi_match": {"query": query, "type": "most_fields",
                          "fields": ["text", "metadata.source^3"]}}]}}},
        )
        bm25_docs = [
            Document(page_content=h["_source"].get("text", ""),
                     metadata=h["_source"].get("metadata", {}))
            for h in resp["hits"]["hits"]
        ]
    except Exception as exc:
        if isinstance(exc, tracing.TraceWriteError):
            raise
        print(f"DEBUG: BM25 failed, vector only: {exc}", flush=True)
        bm25_docs = []
        bm25_error = tracing.error_info(exc)

    if tracing.active():
        tracing.record("retrieval.branch", method="bm25", index=COLLECTION_NAME,
                       score_type="bm25", fallback=bm25_error is not None, error=bm25_error,
                       results=[] if bm25_error else [
                           {**tracing.document_record(d, index=COLLECTION_NAME), "rank": i,
                            "score": hit.get("_score"), "opensearch_id": hit.get("_id")}
                           for i, (d, hit) in enumerate(zip(bm25_docs, resp["hits"]["hits"]), 1)])

    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranked in (vec_docs, bm25_docs):
        for rank, d in enumerate(ranked):
            if d.metadata.get("owner_id") != owner_id:
                continue
            docs[d.page_content] = d
            scores[d.page_content] = scores.get(d.page_content, 0.0) + 1.0 / (60 + rank + 1)
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    result = [docs[key] for key in top]
    if tracing.active():
        tracing.record("retrieval.results", method="hybrid", query=query, k=k, fetch_k=fetch_k,
                       index=COLLECTION_NAME, owner_filter=scope, bm25="enabled", reranker="disabled",
                       score_type="rrf_constant_60", results=[
                           {**tracing.document_record(d, index=COLLECTION_NAME), "rank": i, "score": scores[d.page_content]}
                           for i, d in enumerate(result, 1)])
    return result


def dense_search(query: str, k: int, *, owner_id: str) -> list[Document]:
    """Only vector similarity, with owner filtering. Never calls BM25 or reranks."""
    store = get_vector_store()
    scope = owner_filter(owner_id)
    with tracing.span("retrieval.dense", query=query, k=k, index=COLLECTION_NAME):
        if tracing.active():
            pairs = store.similarity_search_with_score(query, k=k, efficient_filter=scope)
        else:
            pairs = [(d, None) for d in store.similarity_search(query, k=k, efficient_filter=scope)]
        pairs = [(d, score) for d, score in pairs if d.metadata.get("owner_id") == owner_id][:k]
        if tracing.active():
            tracing.record("retrieval.results", method="dense", query=query, k=k, fetch_k=k,
                           index=COLLECTION_NAME, owner_filter=scope, bm25="disabled", reranker="disabled",
                           score_type="opensearch_raw_score", results=[
                               {**tracing.document_record(d, index=COLLECTION_NAME), "rank": i, "score": score}
                               for i, (d, score) in enumerate(pairs, 1)])
        return [d for d, _ in pairs]
