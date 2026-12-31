"""Day 6 item 5: interleaved requests from two owners, via a THREADED FLASK TEST CLIENT.

What this is: several Python threads, each with its own Flask test client, send
requests for two different owners into one app object at the same time. Two
barriers force the requests to be in flight together, so per-request state
(flask.g, the verified owner, cache keys, the owner handed to the graph) has to
stay separate under real thread interleaving.

What this is NOT: a Gunicorn test. There is no Gunicorn, no worker process, no
socket, no real WSGI server and no multi-process isolation here. It says nothing
about how Gunicorn workers or threads behave; that needs a real server run.
Caches, graph and storage are in-memory fakes: no AWS, no model call.
"""
from __future__ import annotations

import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from langchain_core.messages import AIMessage

from app import main

TOKENS = {'tok-a': 'user-a', 'tok-b': 'user-b'}
QUESTION = 'the same question from both owners'


def bearer(token):
    return {'Authorization': f'Bearer {token}'}


class ThreadedFlaskTestClientTests(unittest.TestCase):
    def setUp(self):
        self.app = main.create_app(token_verifier=lambda t: TOKENS[t])
        self.lock = threading.Lock()
        self.cache = {}            # (owner, question) -> answer, an owner-keyed stand-in for the real cache
        self.cache_reads = []      # (owner, hit)
        self.cache_writes = []     # (owner, answer)
        self.graph_owners = []     # owner id handed to the graph, in arrival order
        self.barrier = threading.Barrier(2, timeout=10)

        def get_cached(question, *, owner_id):
            with self.lock:
                hit = self.cache.get((owner_id, question))
                self.cache_reads.append((owner_id, hit is not None))
            return hit

        def put_cached(question, answer, source_doc_ids=None, *, owner_id):
            with self.lock:
                self.cache[(owner_id, question)] = answer
                self.cache_writes.append((owner_id, answer))

        test = self

        class Graph:
            def invoke(self, state):
                with test.lock:
                    test.graph_owners.append(state['owner_id'])
                test.barrier.wait()   # both owners are inside the graph at the same moment
                return {'messages': [AIMessage(content=f"answer-for-{state['owner_id']}")], 'validation': 'pass'}

            def stream(self, state, **_kw):
                with test.lock:
                    test.graph_owners.append(state['owner_id'])
                test.barrier.wait()
                return []

        for p in (patch.object(main, 'get_cached_response', get_cached),
                  patch.object(main, 'cache_response', put_cached),
                  patch.object(main, 'get_rag_app', lambda: Graph())):
            p.start()
            self.addCleanup(p.stop)

    def post_chat(self, token):
        client = self.app.test_client()   # one client per thread
        return client.post('/api/chat', headers=bearer(token),
                           json={'messages': [{'role': 'user', 'content': QUESTION}]})

    def run_pair(self, fn):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {tok: pool.submit(fn, tok) for tok in ('tok-a', 'tok-b')}
            return {tok: f.result(timeout=20) for tok, f in futures.items()}

    def test_simultaneous_chat_requests_keep_owners_and_answers_apart(self):
        results = self.run_pair(self.post_chat)
        for token, owner in TOKENS.items():
            with self.subTest(owner=owner):
                self.assertEqual(results[token].status_code, 200)
                self.assertEqual(results[token].json['message']['content'], f'answer-for-{owner}')
        self.assertCountEqual(self.graph_owners, ['user-a', 'user-b'])
        self.assertCountEqual(self.cache_writes, [('user-a', 'answer-for-user-a'), ('user-b', 'answer-for-user-b')])

    def test_second_round_each_owner_hits_only_their_own_cache_entry(self):
        self.run_pair(self.post_chat)
        self.cache_reads.clear()
        self.graph_owners.clear()
        # Sequential second round: nothing reaches the graph (so the barrier is not used).
        for token, owner in TOKENS.items():
            response = self.post_chat(token)
            self.assertEqual(response.json['message']['content'], f'answer-for-{owner}')
            self.assertTrue(response.json['cached'])
        self.assertEqual(self.graph_owners, [])
        self.assertCountEqual(self.cache_reads, [('user-a', True), ('user-b', True)])

    def test_simultaneous_stream_requests_hand_each_owner_to_the_graph(self):
        def post_stream(token):
            response = self.app.test_client().post(
                '/api/chat/stream', headers=bearer(token),
                json={'messages': [{'role': 'user', 'content': QUESTION}]})
            response.get_data()   # the SSE body is lazy: drain it here, inside this thread, so the graph runs now
            return response

        results = self.run_pair(post_stream)
        for token in TOKENS:
            self.assertEqual(results[token].status_code, 200)
            self.assertIn('text/event-stream', results[token].headers['Content-Type'])
        self.assertCountEqual(self.graph_owners, ['user-a', 'user-b'])

    def test_many_interleaved_identity_requests_never_cross(self):
        def who(i):
            token = 'tok-a' if i % 2 == 0 else 'tok-b'
            client = self.app.test_client()
            response = client.get('/api/me?owner_id=user-a' if token == 'tok-b' else '/api/me?owner_id=user-b',
                                  headers=bearer(token))
            return token, response.status_code, response.json.get('owner_id')

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(who, range(200)))
        self.assertEqual(len(outcomes), 200)
        for token, status, owner in outcomes:
            self.assertEqual(status, 200)
            self.assertEqual(owner, TOKENS[token])

    def test_many_interleaved_uploads_are_attributed_to_the_token_owner(self):
        seen = []

        def fake_upload(data, *, filename, source, owner_id):
            with self.lock:
                seen.append((filename, owner_id, data))
            return {'id': f'job-{filename}', 'status': 'uploaded'}

        def upload(i):
            token = 'tok-a' if i % 2 == 0 else 'tok-b'
            owner = TOKENS[token]
            response = self.app.test_client().post(
                '/api/ingest/file', headers=bearer(token),
                data={'file': (io.BytesIO(owner.encode()), f'{owner}-{i}.txt'),
                      'owner_id': 'user-a' if owner == 'user-b' else 'user-b'})   # spoof attempt
            return response.status_code

        with patch.object(main, 'upload_document_file', fake_upload), ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(upload, range(100)))
        self.assertEqual(set(statuses), {201})
        self.assertEqual(len(seen), 100)
        for filename, owner_id, data in seen:
            self.assertTrue(filename.startswith(owner_id + '-'), (filename, owner_id))
            self.assertEqual(data.decode(), owner_id)

    def test_a_failing_request_for_one_owner_does_not_disturb_the_other(self):
        class Boom:
            def invoke(self, state):
                if state['owner_id'] == 'user-a':
                    raise RuntimeError('graph exploded for A')
                return {'messages': [AIMessage(content='answer-for-user-b')], 'validation': 'pass'}

        with patch.object(main, 'get_rag_app', lambda: Boom()), \
             patch.object(main.evaluation_budget, 'pause_runtime'):
            results = self.run_pair(self.post_chat)
        self.assertEqual(results['tok-a'].status_code, 500)
        self.assertEqual(results['tok-b'].status_code, 200)
        self.assertEqual(results['tok-b'].json['message']['content'], 'answer-for-user-b')
        self.assertNotIn(('user-a', 'answer-for-user-a'), self.cache_writes)


if __name__ == '__main__':
    unittest.main()
