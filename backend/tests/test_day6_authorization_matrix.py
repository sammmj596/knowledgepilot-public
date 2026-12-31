"""Day 6 item 1 and 2: Authorization header matrix and token edge cases.

Offline. No network, no AWS, no model calls. Keys are generated per run.
"""
from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from app import main
from app.auth import AuthConfigurationError, AuthenticationError, CognitoVerifier

ISSUER = 'https://issuer.example'
CLIENT = 'client'

# Every /api route, with the method it accepts.
ALL_API_ROUTES = [
    ('get', '/api/me'), ('get', '/api/ingest/jobs'), ('post', '/api/ingest/file'),
    ('post', '/api/ingest/jobs/j/vectorize'), ('get', '/api/ingest/jobs/j/file'),
    ('post', '/api/chat'), ('post', '/api/chat/stream'),
]


class HeaderMatrixTests(unittest.TestCase):
    """What the before_request hook does with each Authorization header shape."""

    def setUp(self):
        self.seen = []

        def verifier(token):
            self.seen.append(token)
            if token == 'good':
                return 'user-a'
            raise AuthenticationError('bad')

        self.client = main.create_app(token_verifier=verifier).test_client()

    def assert_401(self, response):
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.headers.get('WWW-Authenticate'), 'Bearer')

    def test_rejected_header_shapes_on_every_route(self):
        shapes = {
            'missing': {},
            'empty value': {'Authorization': ''},
            'basic scheme': {'Authorization': 'Basic dXNlcjpwYXNz'},
            'scheme only, no token': {'Authorization': 'Bearer'},
            'scheme plus trailing space only': {'Authorization': 'Bearer '},
            'three tokens': {'Authorization': 'Bearer good good good'},
            'two tokens after scheme': {'Authorization': 'Bearer good extra'},
            'token with no scheme': {'Authorization': 'good'},
            'unknown scheme': {'Authorization': 'Token good'},
        }
        for label, headers in shapes.items():
            for method, path in ALL_API_ROUTES:
                with self.subTest(header=label, route=path):
                    self.assert_401(getattr(self.client, method)(path, headers=headers))
        # Shape errors must be refused before any token is handed to the verifier.
        # (Only the shapes that reach the verifier at all may appear in self.seen.)
        self.assertEqual(self.seen, [])

    def test_unverifiable_token_is_401_with_challenge(self):
        for method, path in ALL_API_ROUTES:
            with self.subTest(route=path):
                self.assert_401(getattr(self.client, method)(path, headers={'Authorization': 'Bearer nope'}))

    def test_scheme_case_and_extra_whitespace_are_accepted_with_a_valid_token(self):
        """Documented behaviour, not a gap: RFC 7235 schemes are case-insensitive and the
        hook splits on any whitespace. The credential itself is still fully verified."""
        for label, value in {'lowercase': 'bearer good', 'uppercase': 'BEARER good',
                             'extra inner spaces': 'Bearer    good',
                             'leading/trailing spaces': '  Bearer good  '}.items():
            with self.subTest(header=label):
                response = self.client.get('/api/me', headers={'Authorization': value})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json['owner_id'], 'user-a')

    def test_scheme_case_does_not_bypass_verification(self):
        response = self.client.get('/api/me', headers={'Authorization': 'bearer nope'})
        self.assert_401(response)

    def test_health_is_the_only_unauthenticated_api_route(self):
        self.assertEqual(self.client.get('/api/health').status_code, 200)

    def test_configuration_error_is_503_on_every_route(self):
        def broken(_token):
            raise AuthConfigurationError('Cognito is not configured')

        client = main.create_app(token_verifier=broken).test_client()
        for method, path in ALL_API_ROUTES:
            with self.subTest(route=path):
                response = getattr(client, method)(path, headers={'Authorization': 'Bearer anything'})
                self.assertEqual(response.status_code, 503)
                self.assertNotIn('WWW-Authenticate', response.headers)

    def test_verifier_returning_unsafe_owner_is_401(self):
        for bad in ('', 'a b', '../x', '*', 'x' * 129):
            client = main.create_app(token_verifier=lambda _t, b=bad: b).test_client()
            with self.subTest(owner=bad):
                self.assertEqual(client.get('/api/me', headers={'Authorization': 'Bearer t'}).status_code, 401)

    def test_stream_route_refuses_before_any_streaming_or_graph_work(self):
        with patch.object(main, 'get_rag_app') as graph, \
             patch.object(main, 'get_cached_response') as cache, \
             patch.object(main, '_stream_answer') as stream:
            response = self.client.post('/api/chat/stream', json={'messages': [{'role': 'user', 'content': 'hi'}]})
            self.assert_401(response)
            self.assertNotIn('text/event-stream', response.headers.get('Content-Type', ''))
            self.assertEqual(response.json, {'error': 'Sign in to continue'})
            for mock in (graph, cache, stream):
                mock.assert_not_called()

    def test_stream_route_refuses_bad_token_before_streaming(self):
        with patch.object(main, 'get_rag_app') as graph, patch.object(main, '_stream_answer') as stream:
            response = self.client.post('/api/chat/stream', headers={'Authorization': 'Bearer nope'},
                                        json={'messages': [{'role': 'user', 'content': 'hi'}]})
            self.assert_401(response)
            self.assertNotIn('text/event-stream', response.headers.get('Content-Type', ''))
            graph.assert_not_called()
            stream.assert_not_called()

    def test_refusals_do_not_leak_a_trace_or_owner(self):
        response = self.client.get('/api/me')
        self.assertNotIn('owner_id', response.get_data(as_text=True))


class TokenEdgeCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def setUp(self):
        self.jwks = Mock()
        self.jwks.get_signing_key_from_jwt.return_value = SimpleNamespace(key=self.key.public_key())
        self.verifier = CognitoVerifier(ISSUER, CLIENT, jwks_client=self.jwks)
        now = int(time.time())
        self.claims = dict(iss=ISSUER, sub='user-a', client_id=CLIENT, token_use='access',
                           iat=now, exp=now + 300)

    def token(self, **overrides):
        return jwt.encode({**self.claims, **overrides}, self.key, algorithm='RS256', headers={'kid': 'key'})

    def test_unknown_kid_is_rejected(self):
        self.jwks.get_signing_key_from_jwt.side_effect = jwt.PyJWKClientError('Unable to find a signing key')
        with self.assertRaises(AuthenticationError):
            self.verifier(self.token())

    def test_jwks_unreachable_fails_closed_directly(self):
        self.jwks.get_signing_key_from_jwt.side_effect = jwt.PyJWKClientConnectionError('timed out')
        with self.assertRaises(AuthenticationError):
            self.verifier(self.token())

    def test_jwks_unreachable_is_401_not_500_over_http(self):
        self.jwks.get_signing_key_from_jwt.side_effect = jwt.PyJWKClientConnectionError('timed out')
        client = main.create_app(token_verifier=self.verifier).test_client()
        response = client.get('/api/me', headers={'Authorization': f'Bearer {self.token()}'})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.headers.get('WWW-Authenticate'), 'Bearer')

    def test_token_without_kid_is_rejected_before_key_lookup(self):
        token = jwt.encode(self.claims, self.key, algorithm='RS256')
        with self.assertRaises(AuthenticationError):
            self.verifier(token)
        self.jwks.get_signing_key_from_jwt.assert_not_called()

    def test_alg_none_is_rejected_before_key_lookup(self):
        unsigned = jwt.encode(self.claims, None, algorithm='none', headers={'kid': 'key'})
        with self.assertRaises(AuthenticationError):
            self.verifier(unsigned)
        self.jwks.get_signing_key_from_jwt.assert_not_called()

    def test_alg_none_is_401_over_http(self):
        unsigned = jwt.encode(self.claims, None, algorithm='none', headers={'kid': 'key'})
        client = main.create_app(token_verifier=self.verifier).test_client()
        self.assertEqual(client.get('/api/me', headers={'Authorization': f'Bearer {unsigned}'}).status_code, 401)

    def test_garbage_tokens_are_rejected(self):
        for garbage in ('x', 'a.b', 'a.b.c', '....', 'éé.é.é'):
            with self.subTest(token=garbage), self.assertRaises(AuthenticationError):
                self.verifier(garbage)

    def test_unsafe_subjects_are_rejected(self):
        for sub in ('', 'x' * 129, 'has space', '*', '../other', 'a/b', 'café', 'a\nb', 'a.b', 'a:b'):
            with self.subTest(sub=sub), self.assertRaises(AuthenticationError):
                self.verifier(self.token(sub=sub))

    def test_non_string_subjects_are_rejected(self):
        # PyJWT >= 2.10 itself rejects a non-string sub; either layer refusing is fine.
        for sub in (123, ['user-a'], None):
            with self.subTest(sub=sub), self.assertRaises(AuthenticationError):
                self.verifier(self.token(sub=sub))

    def test_boundary_subjects_are_accepted(self):
        for sub in ('a', 'x' * 128, 'A-b_9'):
            with self.subTest(sub=sub):
                self.assertEqual(self.verifier(self.token(sub=sub)), sub)


if __name__ == '__main__':
    unittest.main()
