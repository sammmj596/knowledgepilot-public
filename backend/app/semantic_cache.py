from __future__ import annotations

from langchain_community.vectorstores import OpenSearchVectorSearch
from opensearchpy.exceptions import NotFoundError
from app.auth import owner_filter, require_owner
from app.config import OPENSEARCH_URL, OPENSEARCH_USER, OPENSEARCH_PASSWORD
from app.vector_store import get_embeddings
from app.config import RETRIEVAL_MODE, EVAL_CACHE_NAMESPACE, EVAL_BYPASS_CACHES

SIMILARITY_THRESHOLD = 0.92
CACHE_INDEX_NAME = "semantic_response_cache" + ("_dense" if RETRIEVAL_MODE == "dense" else "")
# Legacy entries may contain drafts returned after failed validation. Keep them
# out of the validated delivery path without deleting historical cache data.
CACHE_INDEX_NAME += "_validated_v1"
if EVAL_CACHE_NAMESPACE:
    CACHE_INDEX_NAME = EVAL_CACHE_NAMESPACE + "_" + CACHE_INDEX_NAME

_cache_store: OpenSearchVectorSearch | None = None


def get_cache_store() -> OpenSearchVectorSearch:
    global _cache_store
    if _cache_store is None:
        _cache_store = OpenSearchVectorSearch(
            opensearch_url=OPENSEARCH_URL,
            index_name=CACHE_INDEX_NAME,
            embedding_function=get_embeddings(),
            http_auth=(OPENSEARCH_USER, OPENSEARCH_PASSWORD),
            use_ssl=OPENSEARCH_URL.lower().startswith("https://"),
            verify_certs=True,
            pool_maxsize=10,  # keep connections for parallel sub-question searches
            engine="faiss",
        )
    return _cache_store


def get_cached_response(query: str, *, owner_id: str) -> str | None:
    if EVAL_BYPASS_CACHES:
        require_owner(owner_id)
        return None
    store = get_cache_store()
    try:
        results = store.similarity_search_with_relevance_scores(query, k=1, efficient_filter=owner_filter(owner_id))
    except NotFoundError:
        return None

    if not results:
        return None

    doc, score = results[0]
    if doc.metadata.get("owner_id") != owner_id:
        return None
    if score >= SIMILARITY_THRESHOLD:
        return doc.metadata.get("answer")
    return None


def cache_response(query: str, answer: str, source_doc_ids: list[str] | None = None, *, owner_id: str) -> None:
    if EVAL_BYPASS_CACHES:
        require_owner(owner_id)
        return None
    store = get_cache_store()
    store.add_texts(
        texts=[query],
        metadatas=[{
            "owner_id": require_owner(owner_id),
            "answer": answer,
            "source_doc_ids": ",".join(source_doc_ids or []),
        }]
    )


def clear_cache(*, owner_id: str) -> None:
    """Invalidate only this owner's entries after successful document writes."""
    if EVAL_BYPASS_CACHES:
        require_owner(owner_id)
        return
    try:
        get_cache_store().client.delete_by_query(
            index=CACHE_INDEX_NAME, body={"query": owner_filter(owner_id)}, refresh=True,
        )
    except NotFoundError:
        pass
