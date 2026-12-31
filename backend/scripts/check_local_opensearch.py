"""Exercise real local OpenSearch and OpenAI embeddings; no AWS storage/queue calls."""
from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import OPENSEARCH_URL, COLLECTION_NAME

if urlsplit(OPENSEARCH_URL).hostname not in {'localhost', '127.0.0.1'}:
    raise SystemExit('This smoke test only permits localhost OpenSearch.')

from app.ingestion import ingest_text
from app.vector_store import get_vector_store, hybrid_search
from app.semantic_cache import cache_response, get_cached_response, clear_cache, CACHE_INDEX_NAME
from app.retrieval_cache import cache_retrieval, get_cached_retrieval, clear_retrieval_cache, RETRIEVAL_CACHE_INDEX_NAME
from app.auth import owner_filter

run = uuid4().hex
owner_a, owner_b = f'local-smoke-a-{run}', f'local-smoke-b-{run}'
client = get_vector_store().client
query = 'What is the private launch code?'
try:
    for owner, code in [(owner_a, 'ORCHID-731'), (owner_b, 'CEDAR-482')]:
        assert ingest_text(f'The private launch code is {code}.', {
            'owner_id': owner, 'source': f'{owner}.txt', 'job_id': run,
        }) == 1
    client.indices.refresh(index=COLLECTION_NAME)
    docs_a = hybrid_search(query, owner_id=owner_a)
    docs_b = hybrid_search(query, owner_id=owner_b)
    assert docs_a and all(d.metadata['owner_id'] == owner_a for d in docs_a)
    assert docs_b and all(d.metadata['owner_id'] == owner_b for d in docs_b)
    assert 'ORCHID-731' in docs_a[0].page_content
    assert 'CEDAR-482' in docs_b[0].page_content
    print('PASS: real chunking, embeddings, vector/BM25 retrieval and A/B isolation')
    cache_response(query, 'ORCHID-731', owner_id=owner_a)
    cache_retrieval(query, docs_a, owner_id=owner_a)
    client.indices.refresh(index=f'{CACHE_INDEX_NAME},{RETRIEVAL_CACHE_INDEX_NAME}')
    assert get_cached_response(query, owner_id=owner_a) == 'ORCHID-731'
    assert get_cached_response(query, owner_id=owner_b) is None
    assert get_cached_retrieval(query, owner_id=owner_a)
    assert get_cached_retrieval(query, owner_id=owner_b) is None
    print('PASS: both cache types reject cross-user results for the identical question')
    cache_response(query, 'CEDAR-482', owner_id=owner_b)
    cache_retrieval(query, docs_b, owner_id=owner_b)
    client.indices.refresh(index=f'{CACHE_INDEX_NAME},{RETRIEVAL_CACHE_INDEX_NAME}')
    clear_cache(owner_id=owner_a)
    clear_retrieval_cache(owner_id=owner_a)
    assert get_cached_response(query, owner_id=owner_a) is None
    assert get_cached_retrieval(query, owner_id=owner_a) is None
    assert get_cached_response(query, owner_id=owner_b) == 'CEDAR-482'
    assert get_cached_retrieval(query, owner_id=owner_b)
    print('PASS: invalidating A preserves B caches')
finally:
    for index in (COLLECTION_NAME, CACHE_INDEX_NAME, RETRIEVAL_CACHE_INDEX_NAME):
        if client.indices.exists(index=index):
            for owner in (owner_a, owner_b):
                client.delete_by_query(index=index, body={'query': owner_filter(owner)}, refresh=True)
