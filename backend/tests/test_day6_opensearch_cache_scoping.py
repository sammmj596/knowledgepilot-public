"""Day 6 item 4: cache scoping against a real local OpenSearch. OPT-IN.

Runs only when DAY6_OPENSEARCH_URL is set to a loopback OpenSearch (see
test_day6_opensearch_retrieval_isolation.py). Covers the answer cache
(semantic_cache) and the retrieval cache (retrieval_cache) with throwaway
indices and deterministic fake embeddings.

Identical query text gives an identical fake vector, so a same-owner lookup is a
guaranteed best match; any miss for the other owner is therefore down to the
owner filter, not to similarity.
"""
from __future__ import annotations

import unittest

from langchain_core.documents import Document

from tests import day6_support as support

URL = support.opensearch_url_or_none()
QUESTION = 'what does the protocol say about zebras'


@unittest.skipUnless(URL, 'opt-in: set DAY6_OPENSEARCH_URL to a loopback OpenSearch')
class CacheScopingTests(unittest.TestCase):
    def setUp(self):
        if not support.reachable(URL):
            self.skipTest(f'OpenSearch not reachable at {URL}')
        self.indices = support.ThrowawayIndices(URL)
        self.addCleanup(self.indices.__exit__, None, None, None)  # registered before any index can exist
        self.indices.__enter__()
        from app import retrieval_cache, semantic_cache
        self.sc, self.rc = semantic_cache, retrieval_cache

    def count(self, index, owner):
        client = self.indices.client()
        client.indices.refresh(index=index)
        return client.count(index=index, body={'query': {'term': {'metadata.owner_id.keyword': owner}}})['count']

    def chunk(self, owner, text='chunk text'):
        return Document(page_content=text, metadata={'owner_id': owner, 'source': f'{owner}.txt'})

    # ---- answer cache -------------------------------------------------

    def test_answer_cache_a_writes_b_misses_a_hits(self):
        self.sc.cache_response(QUESTION, 'answer for A', owner_id='user-a')
        self.assertIsNone(self.sc.get_cached_response(QUESTION, owner_id='user-b'))
        self.assertEqual(self.sc.get_cached_response(QUESTION, owner_id='user-a'), 'answer for A')

    def test_answer_cache_same_question_keeps_separate_answers(self):
        self.sc.cache_response(QUESTION, 'answer for A', owner_id='user-a')
        self.sc.cache_response(QUESTION, 'answer for B', owner_id='user-b')
        self.assertEqual(self.sc.get_cached_response(QUESTION, owner_id='user-a'), 'answer for A')
        self.assertEqual(self.sc.get_cached_response(QUESTION, owner_id='user-b'), 'answer for B')

    def test_answer_cache_unknown_owner_misses(self):
        self.sc.cache_response(QUESTION, 'answer for A', owner_id='user-a')
        self.assertIsNone(self.sc.get_cached_response(QUESTION, owner_id='user-nobody'))

    def test_clear_cache_is_scoped_to_one_owner(self):
        self.sc.cache_response(QUESTION, 'answer for A', owner_id='user-a')
        self.sc.cache_response(QUESTION, 'answer for B', owner_id='user-b')
        self.sc.clear_cache(owner_id='user-a')
        self.assertEqual(self.count(self.indices.answer_index, 'user-a'), 0)
        self.assertEqual(self.count(self.indices.answer_index, 'user-b'), 1)
        self.assertIsNone(self.sc.get_cached_response(QUESTION, owner_id='user-a'))
        self.assertEqual(self.sc.get_cached_response(QUESTION, owner_id='user-b'), 'answer for B')

    def test_clear_cache_on_a_missing_index_is_harmless(self):
        self.sc.clear_cache(owner_id='user-a')

    def test_answer_cache_refuses_invalid_owner(self):
        for bad in ('', '*', 'a b', None):
            with self.subTest(owner=bad):
                with self.assertRaises(ValueError):
                    self.sc.cache_response(QUESTION, 'x', owner_id=bad)
                with self.assertRaises(ValueError):
                    self.sc.get_cached_response(QUESTION, owner_id=bad)
                with self.assertRaises(ValueError):
                    self.sc.clear_cache(owner_id=bad)

    # ---- retrieval cache ----------------------------------------------

    def test_retrieval_cache_a_writes_b_misses_a_hits(self):
        self.rc.cache_retrieval(QUESTION, [self.chunk('user-a', 'for A only')], owner_id='user-a')
        self.assertIsNone(self.rc.get_cached_retrieval(QUESTION, owner_id='user-b'))
        hit = self.rc.get_cached_retrieval(QUESTION, owner_id='user-a')
        self.assertEqual([d.page_content for d in hit], ['for A only'])
        self.assertEqual({d.metadata['owner_id'] for d in hit}, {'user-a'})

    def test_retrieval_cache_same_question_keeps_separate_results(self):
        self.rc.cache_retrieval(QUESTION, [self.chunk('user-a', 'for A only')], owner_id='user-a')
        self.rc.cache_retrieval(QUESTION, [self.chunk('user-b', 'for B only')], owner_id='user-b')
        self.assertEqual([d.page_content for d in self.rc.get_cached_retrieval(QUESTION, owner_id='user-a')], ['for A only'])
        self.assertEqual([d.page_content for d in self.rc.get_cached_retrieval(QUESTION, owner_id='user-b')], ['for B only'])

    def test_cache_retrieval_refuses_foreign_documents_and_writes_nothing(self):
        mixed = [self.chunk('user-a', 'mine'), self.chunk('user-b', 'theirs')]
        with self.assertRaises(ValueError):
            self.rc.cache_retrieval(QUESTION, mixed, owner_id='user-a')
        with self.assertRaises(ValueError):
            self.rc.cache_retrieval(QUESTION, [Document(page_content='orphan', metadata={})], owner_id='user-a')
        client = self.indices.client()
        if client.indices.exists(index=self.indices.retrieval_index):
            self.assertEqual(self.count(self.indices.retrieval_index, 'user-a'), 0)
        self.assertIsNone(self.rc.get_cached_retrieval(QUESTION, owner_id='user-a'))

    def test_clear_retrieval_cache_is_scoped_to_one_owner(self):
        self.rc.cache_retrieval(QUESTION, [self.chunk('user-a', 'for A only')], owner_id='user-a')
        self.rc.cache_retrieval(QUESTION, [self.chunk('user-b', 'for B only')], owner_id='user-b')
        self.rc.clear_retrieval_cache(owner_id='user-b')
        self.assertEqual(self.count(self.indices.retrieval_index, 'user-b'), 0)
        self.assertEqual(self.count(self.indices.retrieval_index, 'user-a'), 1)
        self.assertIsNone(self.rc.get_cached_retrieval(QUESTION, owner_id='user-b'))
        self.assertEqual([d.page_content for d in self.rc.get_cached_retrieval(QUESTION, owner_id='user-a')], ['for A only'])

    def test_clear_retrieval_cache_on_a_missing_index_is_harmless(self):
        self.rc.clear_retrieval_cache(owner_id='user-a')

    def test_tampered_entry_with_foreign_chunks_is_not_served(self):
        """Defence in depth: an entry labelled user-a whose stored chunks belong to user-b is refused."""
        import json
        self.rc.cache_retrieval(QUESTION, [self.chunk('user-a', 'mine')], owner_id='user-a')
        client = self.indices.client()
        client.indices.refresh(index=self.indices.retrieval_index)
        hit = client.search(index=self.indices.retrieval_index, body={'query': {'match_all': {}}})['hits']['hits'][0]
        forged = json.dumps([{'page_content': 'theirs', 'metadata': {'owner_id': 'user-b'}}])
        client.update(index=self.indices.retrieval_index, id=hit['_id'],
                      body={'doc': {'metadata': {'chunks': forged}}}, refresh=True)
        self.assertIsNone(self.rc.get_cached_retrieval(QUESTION, owner_id='user-a'))


if __name__ == '__main__':
    unittest.main()
