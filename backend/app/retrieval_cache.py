from __future__ import annotations

import json 

from langchain_community.vectorstores import OpenSearchVectorSearch
from opensearchpy.exceptions import NotFoundError
from langchain_core.documents import Document

from app.auth import owner_filter, require_owner
from app.config import OPENSEARCH_URL, OPENSEARCH_USER, OPENSEARCH_PASSWORD
from app.vector_store import get_embeddings
from app.config import RETRIEVAL_MODE, EVAL_CACHE_NAMESPACE, EVAL_BYPASS_CACHES, RERANK_ENABLED

RETRIEVAL_SIMILARITY_THRESHOLD = 0.85
RETRIEVAL_CACHE_INDEX_NAME = "retrieval_result_cache" + ("_dense" if RETRIEVAL_MODE == "dense" else "")
if RERANK_ENABLED:
    RETRIEVAL_CACHE_INDEX_NAME += "_rerank"  # reranked results must never be mixed with unreranked ones
if EVAL_CACHE_NAMESPACE:
    RETRIEVAL_CACHE_INDEX_NAME = EVAL_CACHE_NAMESPACE + "_" + RETRIEVAL_CACHE_INDEX_NAME

_retrieval_cache_store: OpenSearchVectorSearch | None = None

def get_retrieval_cache_store() -> OpenSearchVectorSearch:
    global _retrieval_cache_store
    if _retrieval_cache_store is None:
        _retrieval_cache_store = OpenSearchVectorSearch(
            opensearch_url=OPENSEARCH_URL,
            index_name=RETRIEVAL_CACHE_INDEX_NAME,
            embedding_function=get_embeddings(),
            http_auth=(OPENSEARCH_USER, OPENSEARCH_PASSWORD),
            use_ssl=OPENSEARCH_URL.lower().startswith("https://"),
            verify_certs=True,
            pool_maxsize=10,  # keep connections for parallel sub-question searches
            engine="faiss",
        )
    return _retrieval_cache_store

def get_cached_retrieval(query: str, *, owner_id: str) -> list[Document] | None:
    if EVAL_BYPASS_CACHES:
        require_owner(owner_id)
        return None
    store = get_retrieval_cache_store()
    try:
        results = store.similarity_search_with_relevance_scores(query, k=1, efficient_filter=owner_filter(owner_id))
    except NotFoundError:
        return None
    
    if not results:
        return None

    doc, score = results[0]
    if doc.metadata.get("owner_id") != owner_id:
        return None
    if score < RETRIEVAL_SIMILARITY_THRESHOLD:
        return None

    raw_chunks = doc.metadata.get("chunks")
    if not raw_chunks:
        return None

    chunk_dicts = json.loads(raw_chunks)
    if any(c.get("metadata", {}).get("owner_id") != owner_id for c in chunk_dicts):
        return None
    return [
        Document(page_content=c["page_content"], metadata = c.get("metadata", {}))
        for c in chunk_dicts
    ]

def cache_retrieval(query: str, docs: list[Document], *, owner_id: str) -> None:
    require_owner(owner_id)
    if any(d.metadata.get("owner_id") != owner_id for d in docs):
        raise ValueError("Cannot cache another owner's documents")
    if not docs:
        return
    if EVAL_BYPASS_CACHES:
        require_owner(owner_id)
        return None
    store = get_retrieval_cache_store()
    chunk_dicts = [
        {"page_content": d.page_content, "metadata": d.metadata}
        for d in docs
    ]
    store.add_texts(
        texts = [query],
        metadatas=[{"owner_id": owner_id, "chunks": json.dumps(chunk_dicts)}]
    )


def clear_retrieval_cache(*, owner_id: str) -> None:
    """Invalidate only this owner's entries after successful document writes."""
    if EVAL_BYPASS_CACHES:
        require_owner(owner_id)
        return
    try:
        get_retrieval_cache_store().client.delete_by_query(
            index=RETRIEVAL_CACHE_INDEX_NAME, body={"query": owner_filter(owner_id)}, refresh=True,
        )
    except NotFoundError:
        pass
