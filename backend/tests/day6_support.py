"""Shared helpers for the Day 6 opt-in local-OpenSearch tests. Not a test module.

The opt-in tests only run when DAY6_OPENSEARCH_URL points at a loopback OpenSearch
(for example http://127.0.0.1:9200 from backend/docker-compose.local.yml). They
create uniquely named throwaway indices and delete only those indices afterwards.
Embeddings are deterministic and local: no model call, no Redis, no network
beyond the loopback OpenSearch.
"""
from __future__ import annotations

import hashlib
import os
import uuid
from contextlib import ExitStack
from unittest.mock import patch
from urllib.parse import urlparse

from langchain_core.embeddings import Embeddings

DIM = 8
LOOPBACK = {'127.0.0.1', 'localhost', '::1'}


class FakeEmbeddings(Embeddings):
    """Same text -> same unit vector; different text -> (almost surely) different vector."""

    def _vec(self, text: str) -> list[float]:
        raw = hashlib.sha256(text.encode('utf-8')).digest()[:DIM]
        vec = [b + 1.0 for b in raw]
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def opensearch_url_or_none() -> str | None:
    """Return the opt-in URL if it is set and is loopback; never anything else."""
    url = os.environ.get('DAY6_OPENSEARCH_URL', '').strip()
    if not url:
        return None
    host = urlparse(url).hostname
    if host not in LOOPBACK:
        raise RuntimeError(f'DAY6_OPENSEARCH_URL must be a loopback address, got host {host!r}')
    return url


def reachable(url: str) -> bool:
    from opensearchpy import OpenSearch
    try:
        return bool(OpenSearch(hosts=[url], timeout=3).ping())
    except Exception:
        return False


class ThrowawayIndices:
    """Points the app's three OpenSearch-backed stores at throwaway indices on a local node."""

    def __init__(self, url: str):
        self.url = url
        self.token = 'day6test_' + uuid.uuid4().hex[:10]
        self.docs_index = f'{self.token}_docs'
        self.answer_index = f'{self.token}_answers'
        self.retrieval_index = f'{self.token}_retrieval'
        self._stack = ExitStack()

    def __enter__(self):
        try:
            return self._enter()
        except BaseException:
            self._stack.close()  # a half-applied set of patches must not leak
            raise

    def _enter(self):
        from app import retrieval_cache, semantic_cache, vector_store
        enter = self._stack.enter_context
        fake = lambda: FakeEmbeddings()  # noqa: E731
        enter(patch.object(vector_store, 'OPENSEARCH_URL', self.url))
        enter(patch.object(vector_store, 'COLLECTION_NAME', self.docs_index))
        enter(patch.object(vector_store, 'get_embeddings', fake))
        enter(patch.object(vector_store, 'RETRIEVAL_MODE', 'hybrid'))
        enter(patch.object(vector_store, 'RERANK_ENABLED', False))
        enter(patch.object(vector_store, '_store', None))
        enter(patch.object(semantic_cache, 'OPENSEARCH_URL', self.url))
        enter(patch.object(semantic_cache, 'CACHE_INDEX_NAME', self.answer_index))
        enter(patch.object(semantic_cache, 'get_embeddings', fake))
        enter(patch.object(semantic_cache, 'EVAL_BYPASS_CACHES', False))
        enter(patch.object(semantic_cache, '_cache_store', None))
        enter(patch.object(retrieval_cache, 'OPENSEARCH_URL', self.url))
        enter(patch.object(retrieval_cache, 'RETRIEVAL_CACHE_INDEX_NAME', self.retrieval_index))
        enter(patch.object(retrieval_cache, 'get_embeddings', fake))
        enter(patch.object(retrieval_cache, 'EVAL_BYPASS_CACHES', False))
        enter(patch.object(retrieval_cache, '_retrieval_cache_store', None))
        return self

    def client(self):
        from opensearchpy import OpenSearch
        return OpenSearch(hosts=[self.url], timeout=10)

    def __exit__(self, *exc):
        """Delete only this object's three throwaway indices, then undo the patches.

        Safe to call when __enter__ never ran or only part-ran, and safe to call
        twice. A failed delete of one index does not stop the others; the first
        failure is raised after all three were attempted.
        """
        first_error = None
        try:
            client = self.client()
            for name in (self.docs_index, self.answer_index, self.retrieval_index):
                assert name.startswith('day6test_'), name  # never delete anything else
                try:
                    client.indices.delete(index=name, ignore_unavailable=True)
                except Exception as error:  # keep going: try the remaining names
                    first_error = first_error or error
        finally:
            self._stack.close()
        if first_error is not None:
            raise first_error
        return False
