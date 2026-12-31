"""Offline tests of the opt-in evaluation controls: dense retrieval mode, cache namespace and cache bypass. Absent settings keep the defaults."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from app import retrieval_cache, semantic_cache, vector_store

BACKEND = Path(__file__).resolve().parents[1]


def run_python(code, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith('RAG_')}
    clean.update(OPENAI_API_KEY='fixture', SQS_QUEUE_URL='fixture', **env)
    return subprocess.run([sys.executable, '-c', code], cwd=BACKEND, env=clean, capture_output=True, text=True)


class CacheBypassTests(unittest.TestCase):
    def test_bypass_never_touches_the_cache_stores(self):
        with patch.object(semantic_cache, 'EVAL_BYPASS_CACHES', True), patch.object(retrieval_cache, 'EVAL_BYPASS_CACHES', True), \
                patch.object(semantic_cache, 'get_cache_store') as answers, patch.object(retrieval_cache, 'get_retrieval_cache_store') as passages:
            self.assertIsNone(semantic_cache.get_cached_response('q', owner_id='owner-a'))
            semantic_cache.cache_response('q', 'a', owner_id='owner-a')
            semantic_cache.clear_cache(owner_id='owner-a')
            self.assertIsNone(retrieval_cache.get_cached_retrieval('q', owner_id='owner-a'))
            retrieval_cache.cache_retrieval('q', [Document(page_content='p', metadata={'owner_id': 'owner-a'})], owner_id='owner-a')
            retrieval_cache.clear_retrieval_cache(owner_id='owner-a')
            answers.assert_not_called()
            passages.assert_not_called()

    def test_without_bypass_the_stores_are_used(self):
        with patch.object(semantic_cache, 'EVAL_BYPASS_CACHES', False), patch.object(semantic_cache, 'get_cache_store') as answers:
            answers.return_value.similarity_search_with_relevance_scores.return_value = []
            self.assertIsNone(semantic_cache.get_cached_response('q', owner_id='owner-a'))
            answers.assert_called_once()


class DenseModeTests(unittest.TestCase):
    def test_dense_mode_skips_bm25_and_fusion(self):
        with patch.object(vector_store, 'RETRIEVAL_MODE', 'dense'), patch.object(vector_store, 'dense_search', return_value=['d']) as dense, \
                patch.object(vector_store, 'get_vector_store') as store:
            self.assertEqual(vector_store.hybrid_search('q', k=2, owner_id='owner-a'), ['d'])
            dense.assert_called_once_with('q', k=2, owner_id='owner-a')
            store.assert_not_called()

    def test_dense_search_keeps_only_the_owners_documents_up_to_k(self):
        docs = [Document(page_content=str(i), metadata={'owner_id': 'owner-a' if i % 2 == 0 else 'owner-b'}) for i in range(6)]
        with patch.object(vector_store, 'get_vector_store') as store:
            store.return_value.similarity_search.return_value = docs
            found = vector_store.dense_search('q', 2, owner_id='owner-a')
        self.assertEqual([d.page_content for d in found], ['0', '2'])
        store.return_value.client.search.assert_not_called()


class SettingsTests(unittest.TestCase):
    def test_absent_settings_keep_the_defaults(self):
        done = run_python('from app import config, retrieval_cache as r, semantic_cache as s; '
                          'print(config.RETRIEVAL_MODE, config.EVAL_BYPASS_CACHES, repr(config.EVAL_CACHE_NAMESPACE), r.RETRIEVAL_CACHE_INDEX_NAME, s.CACHE_INDEX_NAME)')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ['hybrid', 'False', "''", 'retrieval_result_cache', 'semantic_response_cache_validated_v1'])

    def test_namespace_and_dense_mode_change_only_the_cache_index_names(self):
        done = run_python('from app import retrieval_cache as r, semantic_cache as s; print(r.RETRIEVAL_CACHE_INDEX_NAME, s.CACHE_INDEX_NAME)',
                          RAG_EVAL_CACHE_NAMESPACE='bench-1', RAG_RETRIEVAL_MODE='dense')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ['bench-1_retrieval_result_cache_dense', 'bench-1_semantic_response_cache_dense_validated_v1'])

    def test_invalid_settings_stop_the_import(self):
        for env, message in [({'RAG_RETRIEVAL_MODE': 'sparse'}, 'must be hybrid or dense'),
                             ({'RAG_EVAL_CACHE_NAMESPACE': 'Bad Name'}, 'Invalid evaluation cache namespace'),
                             ({'RAG_EVAL_BYPASS_CACHES': '2'}, 'must be 0 or 1')]:
            with self.subTest(env=env):
                done = run_python('import app.config', **env)
                self.assertNotEqual(done.returncode, 0)
                self.assertIn(message, done.stderr)


if __name__ == '__main__':
    unittest.main()
