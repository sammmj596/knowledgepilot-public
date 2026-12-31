"""Day 6 item 3: retrieval isolation against a real local OpenSearch index. OPT-IN.

Runs only when DAY6_OPENSEARCH_URL is set to a loopback OpenSearch, e.g.
  DAY6_OPENSEARCH_URL=http://127.0.0.1:9200
Otherwise every test is skipped (the default suite stays offline).

The index is created by the same library call production uses (first
add_documents), so its mapping is the real dynamic mapping, including the
metadata.owner_id.keyword subfield that owner_filter targets. Embeddings are
deterministic fakes. Throwaway index names; only those are deleted.
"""
from __future__ import annotations

import unittest

from langchain_core.documents import Document

from tests import day6_support as support

URL = support.opensearch_url_or_none()

A_TEXTS = ['alpha lattice reduction notes', 'alpha graph colouring notes']
B_TEXTS = ['bravo zebra protocol secret', 'bravo harbour logistics plan']
LEGACY_TEXT = 'legacy orphan chunk without any owner'


@unittest.skipUnless(URL, 'opt-in: set DAY6_OPENSEARCH_URL to a loopback OpenSearch')
class RetrievalIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not support.reachable(URL):
            raise unittest.SkipTest(f'OpenSearch not reachable at {URL}')
        cls.indices = support.ThrowawayIndices(URL)
        # Register cleanup BEFORE anything can create an index, so it runs even if
        # setUpClass fails part-way (tearDownClass is not called in that case).
        cls.addClassCleanup(cls.indices.__exit__, None, None, None)
        cls.indices.__enter__()
        from app import vector_store
        cls.vs = vector_store
        store = vector_store.get_vector_store()
        docs = (
            [Document(page_content=t, metadata={'owner_id': 'user-a', 'source': 'a.txt', 'chunk_index': i})
             for i, t in enumerate(A_TEXTS)]
            + [Document(page_content=t, metadata={'owner_id': 'user-b', 'source': 'b.txt', 'chunk_index': i})
               for i, t in enumerate(B_TEXTS)]
            + [Document(page_content=LEGACY_TEXT, metadata={'source': 'legacy.txt', 'chunk_index': 0})]
        )
        store.add_documents(docs)
        store.client.indices.refresh(index=cls.indices.docs_index)

    def texts(self, docs):
        return [d.page_content for d in docs]

    def test_mapping_has_the_keyword_subfield_the_filter_uses(self):
        mapping = self.vs.get_vector_store().client.indices.get_mapping(index=self.indices.docs_index)
        props = mapping[self.indices.docs_index]['mappings']['properties']['metadata']['properties']
        self.assertIn('keyword', props['owner_id']['fields'])

    def test_legacy_chunk_exists_without_an_owner(self):
        client = self.vs.get_vector_store().client
        self.assertEqual(client.count(index=self.indices.docs_index)['count'], 5)
        hit = client.search(index=self.indices.docs_index,
                            body={'query': {'match': {'text': 'orphan'}}})['hits']['hits'][0]
        self.assertNotIn('owner_id', hit['_source']['metadata'])

    def test_hybrid_search_returns_only_the_callers_chunks(self):
        for owner, mine, theirs in (('user-a', A_TEXTS, B_TEXTS), ('user-b', B_TEXTS, A_TEXTS)):
            # Ask with the other owner's exact text, and with a rare word only they have.
            for query in (theirs[0], theirs[0].split()[1], mine[0], 'orphan'):
                with self.subTest(owner=owner, query=query):
                    got = self.texts(self.vs.hybrid_search(query, k=10, owner_id=owner))
                    self.assertTrue(set(got) <= set(mine), got)
                    self.assertNotIn(LEGACY_TEXT, got)

    def test_hybrid_search_finds_own_chunk(self):
        got = self.texts(self.vs.hybrid_search(A_TEXTS[0], k=3, owner_id='user-a'))
        self.assertEqual(got[0], A_TEXTS[0])

    def test_dense_search_returns_only_the_callers_chunks(self):
        for owner, mine, theirs in (('user-a', A_TEXTS, B_TEXTS), ('user-b', B_TEXTS, A_TEXTS)):
            for query in (theirs[0], mine[0], LEGACY_TEXT):
                with self.subTest(owner=owner, query=query):
                    # k is larger than the owner's chunk count: the filter must stop the
                    # result being topped up with someone else's chunks.
                    got = self.texts(self.vs.dense_search(query, k=10, owner_id=owner))
                    self.assertTrue(set(got) <= set(mine), got)
                    self.assertNotIn(LEGACY_TEXT, got)

    def test_every_returned_document_carries_the_callers_owner_id(self):
        for fn in (lambda o: self.vs.hybrid_search('notes', k=10, owner_id=o),
                   lambda o: self.vs.dense_search('notes', k=10, owner_id=o)):
            for owner in ('user-a', 'user-b'):
                with self.subTest(owner=owner):
                    docs = fn(owner)
                    self.assertTrue(docs)
                    self.assertTrue(all(d.metadata.get('owner_id') == owner for d in docs))

    def test_store_stats_count_only_the_callers_chunks(self):
        for owner, mine, source in (('user-a', A_TEXTS, 'a.txt'), ('user-b', B_TEXTS, 'b.txt')):
            with self.subTest(owner=owner):
                stats = self.vs.get_store_stats(owner_id=owner, limit=10)
                self.assertEqual(stats['count'], len(mine))
                self.assertEqual(set(stats['sources']), {source})
                previews = {s['preview'] for s in stats['samples']}
                self.assertEqual(previews, set(mine))

    def test_store_stats_source_filter_cannot_reach_another_owners_source(self):
        stats = self.vs.get_store_stats(owner_id='user-a', source='b.txt', limit=10)
        self.assertEqual(stats['samples'], [])
        self.assertEqual(stats['sources'], {})

    def test_unknown_owner_sees_nothing(self):
        self.assertEqual(self.vs.hybrid_search(A_TEXTS[0], k=10, owner_id='user-nobody'), [])
        self.assertEqual(self.vs.dense_search(A_TEXTS[0], k=10, owner_id='user-nobody'), [])
        self.assertEqual(self.vs.get_store_stats(owner_id='user-nobody')['count'], 0)

    def test_invalid_owner_is_refused_before_any_query(self):
        for bad in ('', '*', 'a b', '../x', None):
            with self.subTest(owner=bad):
                for fn in (lambda: self.vs.hybrid_search('notes', k=10, owner_id=bad),
                           lambda: self.vs.dense_search('notes', k=10, owner_id=bad)):
                    with self.assertRaises(ValueError):
                        fn()
                with self.assertRaises(ValueError):
                    self.vs.get_store_stats(owner_id=bad)


if __name__ == '__main__':
    unittest.main()
