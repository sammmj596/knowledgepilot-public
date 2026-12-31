"""Day 6 item 7: every /api route is covered by an owner-scoping test.

The route list is read from the live Flask url_map, so a route added later makes
this file fail until someone records which test covers it. Two checks:

1. COVERAGE must name, for every /api route except the public health check, at
   least one test that exists (resolved by import, so renames break it).
2. Every route that changes state (any method other than GET/HEAD/OPTIONS) must
   refuse an unauthenticated request without touching any collaborator.

COVERAGE entries are 'module.Class.test_name'.
"""
from __future__ import annotations

import importlib
import unittest
from unittest.mock import patch

from app import main

SAFE_METHODS = {'GET', 'HEAD', 'OPTIONS'}
PUBLIC = {'/api/health'}

COVERAGE = {
    ('POST', '/api/chat'): [
        'test_user_isolation.RouteIsolationTests.test_chat_cache_and_graph_use_verified_owner',
        'test_day6_threaded_client_interleaving.ThreadedFlaskTestClientTests.test_simultaneous_chat_requests_keep_owners_and_answers_apart',
        'test_day6_threaded_client_interleaving.ThreadedFlaskTestClientTests.test_second_round_each_owner_hits_only_their_own_cache_entry',
    ],
    ('POST', '/api/chat/stream'): [
        'test_user_isolation.RouteIsolationTests.test_stream_owner_survives_request_context',
        'test_day6_threaded_client_interleaving.ThreadedFlaskTestClientTests.test_simultaneous_stream_requests_hand_each_owner_to_the_graph',
        'test_day6_authorization_matrix.HeaderMatrixTests.test_stream_route_refuses_before_any_streaming_or_graph_work',
    ],
    ('POST', '/api/ingest/file'): [
        'test_user_isolation.RouteIsolationTests.test_upload_owner_is_taken_from_token',
        'test_day6_cross_user_jobs.CrossUserJobTests.test_upload_form_owner_field_cannot_assign_a_job_to_someone_else',
        'test_day6_threaded_client_interleaving.ThreadedFlaskTestClientTests.test_many_interleaved_uploads_are_attributed_to_the_token_owner',
    ],
    ('POST', '/api/ingest/jobs/<job_id>/vectorize'): [
        'test_user_isolation.RouteIsolationTests.test_foreign_job_cannot_be_queued_or_downloaded',
        'test_day6_cross_user_jobs.CrossUserJobTests.test_b_cannot_queue_a_job_and_nothing_is_sent',
        'test_day6_cross_user_jobs.CrossUserJobTests.test_legacy_job_without_an_owner_is_invisible_to_everyone',
    ],
    ('GET', '/api/me'): [
        'test_user_isolation.RouteIsolationTests.test_identity_comes_from_verified_token',
        'test_day6_threaded_client_interleaving.ThreadedFlaskTestClientTests.test_many_interleaved_identity_requests_never_cross',
    ],
    ('GET', '/api/ingest/jobs'): [
        'test_user_isolation.RouteIsolationTests.test_listing_uses_verified_owner_not_query_parameter',
        'test_day6_cross_user_jobs.CrossUserJobTests.test_b_cannot_list_a_job',
    ],
    ('GET', '/api/ingest/jobs/<job_id>/file'): [
        'test_user_isolation.RouteIsolationTests.test_foreign_job_cannot_be_queued_or_downloaded',
        'test_day6_cross_user_jobs.CrossUserJobTests.test_b_cannot_download_a_file_and_storage_is_not_read',
    ],
}


def api_routes():
    app = main.create_app(token_verifier=lambda t: 'user-a')
    found = set()
    for rule in app.url_map.iter_rules():
        if not rule.rule.startswith('/api') or rule.rule in PUBLIC:
            continue
        for method in rule.methods - {'HEAD', 'OPTIONS'}:
            found.add((method, rule.rule))
    return app, found


def resolve(dotted):
    module_name, class_name, test_name = dotted.split('.')
    module = importlib.import_module(f'tests.{module_name}')
    return getattr(getattr(module, class_name), test_name)


class RouteCoverageTests(unittest.TestCase):
    def test_the_coverage_table_matches_the_real_routes_exactly(self):
        _, found = api_routes()
        self.assertEqual(found, set(COVERAGE),
                         'a route was added or removed: record which owner-scoping test covers it')

    def test_every_listed_covering_test_exists(self):
        for route, tests in COVERAGE.items():
            self.assertTrue(tests, route)
            for dotted in tests:
                with self.subTest(route=route, test=dotted):
                    self.assertTrue(callable(resolve(dotted)))

    def test_every_state_changing_route_has_a_day6_or_existing_owner_test(self):
        mutating = {r for r in COVERAGE if r[0] not in SAFE_METHODS}
        self.assertEqual({p for _, p in mutating},
                         {'/api/chat', '/api/chat/stream', '/api/ingest/file',
                          '/api/ingest/jobs/<job_id>/vectorize'})
        for route in mutating:
            self.assertGreaterEqual(len(COVERAGE[route]), 2, route)

    def test_every_route_refuses_unauthenticated_requests_without_touching_anything(self):
        app, found = api_routes()
        client = app.test_client()
        with patch.object(main, 'upload_document_file') as upload, \
             patch.object(main.sqs, 'send_message') as send, \
             patch.object(main, 'get_rag_app') as graph, \
             patch.object(main, 'get_cached_response') as cache_read, \
             patch.object(main, 'cache_response') as cache_write, \
             patch.object(main, 'get_owned_ingestion_job') as lookup, \
             patch.object(main, 'list_ingestion_jobs') as listing, \
             patch.object(main, 'download_bytes') as download:
            for method, rule in sorted(found):
                path = rule.replace('<job_id>', 'some-job')
                with self.subTest(route=(method, rule)):
                    response = client.open(path, method=method)
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(response.headers.get('WWW-Authenticate'), 'Bearer')
            for mock in (upload, send, graph, cache_read, cache_write, lookup, listing, download):
                mock.assert_not_called()


if __name__ == '__main__':
    unittest.main()
