from __future__ import annotations

import io
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from app import main, semantic_cache, retrieval_cache, vector_store


class RouteIsolationTests(unittest.TestCase):
    def setUp(self):
        self.app = main.create_app(token_verifier=lambda token: {'a':'user-a', 'b':'user-b'}[token])
        self.client = self.app.test_client()
        self.a = {'Authorization': 'Bearer a'}
        self.b = {'Authorization': 'Bearer b'}

    def test_every_data_route_requires_authentication(self):
        for method, path in [('get','/api/me'), ('get','/api/ingest/jobs'), ('post','/api/ingest/file'),
                             ('post','/api/ingest/jobs/a/vectorize'), ('get','/api/ingest/jobs/a/file'),
                             ('post','/api/chat'), ('post','/api/chat/stream')]:
            with self.subTest(path=path):
                self.assertEqual(getattr(self.client, method)(path).status_code, 401)

    def test_identity_comes_from_verified_token(self):
        response = self.client.get('/api/me?owner_id=user-a', headers=self.b)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['owner_id'], 'user-b')
        self.assertEqual(response.headers['Cache-Control'], 'no-store')

    def test_listing_uses_verified_owner_not_query_parameter(self):
        with patch.object(main, 'list_ingestion_jobs', return_value=[]) as listing:
            self.assertEqual(self.client.get('/api/ingest/jobs?owner_id=user-a', headers=self.b).status_code, 200)
            self.assertEqual(listing.call_args.kwargs['owner_id'], 'user-b')

    def test_foreign_job_cannot_be_queued_or_downloaded(self):
        with patch.object(main, 'get_owned_ingestion_job', return_value=None) as lookup, \
             patch.object(main.sqs, 'send_message') as send, \
             patch.object(main, 'download_bytes') as download:
            self.assertEqual(self.client.post('/api/ingest/jobs/a/vectorize', headers=self.b).status_code, 404)
            self.assertEqual(self.client.get('/api/ingest/jobs/a/file', headers=self.b).status_code, 404)
            lookup.assert_called_with('a', owner_id='user-b')
            send.assert_not_called()
            download.assert_not_called()

    def test_upload_owner_is_taken_from_token(self):
        job = {'id':'j', 'status':'uploaded'}
        with patch.object(main, 'upload_document_file', return_value=job) as upload:
            result = self.client.post('/api/ingest/file', headers=self.b,
                data={'file': (io.BytesIO(b'private'), 'test.txt'), 'owner_id':'user-a'})
            self.assertEqual(result.status_code, 201)
            self.assertEqual(upload.call_args.kwargs['owner_id'], 'user-b')

    def test_chat_cache_and_graph_use_verified_owner(self):
        graph = Mock()
        graph.invoke.return_value = {'messages': [AIMessage(content='answer')], 'validation': 'pass'}
        with patch.object(main, 'get_cached_response', return_value=None) as cache, \
             patch.object(main, 'cache_response') as write, \
             patch.object(main, 'get_rag_app', return_value=graph):
            result = self.client.post('/api/chat', headers=self.b,
                json={'messages':[{'role':'user','content':'question'}], 'owner_id':'user-a'})
            self.assertEqual(result.status_code, 200)
            cache.assert_called_once_with('question', owner_id='user-b')
            self.assertEqual(graph.invoke.call_args.args[0]['owner_id'], 'user-b')
            self.assertEqual(write.call_args.kwargs['owner_id'], 'user-b')

    def test_stream_owner_survives_request_context(self):
        graph = Mock()
        graph.stream.return_value = []
        with patch.object(main, 'get_cached_response', return_value=None) as cache, \
             patch.object(main, 'get_rag_app', return_value=graph):
            result = self.client.post('/api/chat/stream', headers=self.b,
                json={'messages':[{'role':'user','content':'question'}]})
            self.assertIn(b'"type": "done"', result.data)
            cache.assert_called_once_with('question', owner_id='user-b')
            self.assertEqual(graph.stream.call_args.args[0]['owner_id'], 'user-b')


class SearchIsolationTests(unittest.TestCase):
    def test_both_cache_reads_filter_by_owner_and_reject_foreign_results(self):
        for module, factory, read in (
            (semantic_cache, 'get_cache_store', semantic_cache.get_cached_response),
            (retrieval_cache, 'get_retrieval_cache_store', retrieval_cache.get_cached_retrieval),
        ):
            store = Mock()
            store.similarity_search_with_relevance_scores.return_value = [
                (Document(page_content='private', metadata={'owner_id':'user-a', 'answer':'secret'}), 1.0)]
            with self.subTest(module=module.__name__), patch.object(module, factory, return_value=store):
                self.assertIsNone(read('question', owner_id='user-b'))
                self.assertEqual(store.similarity_search_with_relevance_scores.call_args.kwargs['efficient_filter'],
                                 {'term':{'metadata.owner_id.keyword':'user-b'}})

    def test_dense_and_keyword_search_both_filter_before_ranking(self):
        store = Mock()
        store.similarity_search.return_value = []
        store.client.search.return_value = {'hits':{'hits':[]}}
        with patch.object(vector_store, 'get_vector_store', return_value=store):
            self.assertEqual(vector_store.hybrid_search('question', owner_id='user-b'), [])
        self.assertEqual(store.similarity_search.call_args.kwargs['efficient_filter'],
                         {'term':{'metadata.owner_id.keyword':'user-b'}})
        filters = store.client.search.call_args.kwargs['body']['query']['bool']['filter']
        self.assertEqual(filters, [{'term':{'metadata.owner_id.keyword':'user-b'}}])


class AdditionalBoundaryTests(unittest.TestCase):
    def test_health_remains_public_without_loading_cognito_keys(self):
        verifier = Mock(side_effect=AssertionError('must not authenticate health'))
        with patch.object(main, 'mcp_tools_available', return_value=False), \
             patch.object(main, 'mcp_load_error', return_value=None):
            response = main.create_app(token_verifier=verifier).test_client().get('/api/health')
        self.assertEqual(response.status_code, 200)
        verifier.assert_not_called()

    def test_unconfigured_backend_fails_closed(self):
        from app.auth import AuthConfigurationError
        client = main.create_app(token_verifier=Mock(side_effect=AuthConfigurationError())).test_client()
        self.assertEqual(client.get('/api/ingest/jobs', headers={'Authorization':'Bearer token'}).status_code, 503)

    def test_invalid_token_cannot_reach_job_storage(self):
        from app.auth import AuthenticationError
        client = main.create_app(token_verifier=Mock(side_effect=AuthenticationError())).test_client()
        with patch.object(main, 'list_ingestion_jobs') as listing:
            response = client.get('/api/ingest/jobs', headers={'Authorization':'Bearer bad'})
        self.assertEqual(response.status_code, 401)
        listing.assert_not_called()

    def test_owner_can_download_only_the_db_file_pointer(self):
        job = {'file_path':'a/private.txt','metadata':{'filename':'private.txt'}}
        client = main.create_app(token_verifier=lambda _: 'user-a').test_client()
        with patch.object(main, 'get_owned_ingestion_job', return_value=job), \
             patch.object(main, 'download_bytes', return_value=b'my private file') as download:
            response = client.get('/api/ingest/jobs/a/file?key=b/other.txt', headers={'Authorization':'Bearer a'})
        self.assertEqual(response.data, b'my private file')
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        download.assert_called_once_with('a/private.txt')

    def test_retrieval_cache_rejects_foreign_chunks_inside_owned_entry(self):
        import json
        store = Mock()
        store.similarity_search_with_relevance_scores.return_value = [
            (Document(page_content='q', metadata={'owner_id':'user-b',
                'chunks':json.dumps([{'page_content':'secret','metadata':{'owner_id':'user-a'}}])}),1.0)]
        with patch.object(retrieval_cache, 'get_retrieval_cache_store', return_value=store):
            self.assertIsNone(retrieval_cache.get_cached_retrieval('q',owner_id='user-b'))

    def test_foreign_or_unowned_search_hits_are_not_returned(self):
        store = Mock()
        store.similarity_search.return_value = [Document(page_content='secret',metadata={'owner_id':'user-a'}),
                                                Document(page_content='legacy')]
        store.client.search.return_value = {'hits':{'hits':[
            {'_source':{'text':'mine','metadata':{'owner_id':'user-b'}}},
            {'_source':{'text':'foreign','metadata':{'owner_id':'user-a'}}}]}}
        with patch.object(vector_store,'get_vector_store',return_value=store):
            docs = vector_store.hybrid_search('q',owner_id='user-b')
        self.assertEqual([d.page_content for d in docs],['mine'])
