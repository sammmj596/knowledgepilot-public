from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from app.auth import AuthenticationError, AuthConfigurationError, CognitoVerifier, configured_verifier


class TokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def setUp(self):
        self.jwks = Mock()
        self.jwks.get_signing_key_from_jwt.return_value = SimpleNamespace(key=self.key.public_key())
        self.verifier = CognitoVerifier('https://issuer.example', 'client', jwks_client=self.jwks)
        self.claims = dict(iss='https://issuer.example', sub='user-a', client_id='client',
                           token_use='access', iat=int(time.time()), exp=int(time.time()) + 300)

    def token(self, **overrides):
        return jwt.encode({**self.claims, **overrides}, self.key, algorithm='RS256', headers={'kid':'key'})

    def test_valid_access_token_returns_subject(self):
        self.assertEqual(self.verifier(self.token()), 'user-a')

    def test_wrong_claims_are_rejected(self):
        for overrides in ({'iss':'https://attacker.example'}, {'client_id':'other'},
                          {'token_use':'id'}, {'exp':0}, {'iat':int(time.time()) + 300}, {'sub':''}):
            with self.subTest(overrides=overrides), self.assertRaises(AuthenticationError):
                self.verifier(self.token(**overrides))

    def test_missing_required_claims_are_rejected(self):
        for name in self.claims:
            claims = self.claims.copy()
            del claims[name]
            with self.subTest(name=name), self.assertRaises(AuthenticationError):
                self.verifier(jwt.encode(claims, self.key, algorithm='RS256', headers={'kid':'key'}))

    def test_forged_signature_is_rejected(self):
        with self.assertRaises(AuthenticationError):
            self.verifier(jwt.encode(self.claims, self.other_key, algorithm='RS256', headers={'kid':'key'}))

    def test_wrong_algorithm_rejected_before_key_lookup(self):
        with self.assertRaises(AuthenticationError):
            self.verifier(jwt.encode(self.claims, 'offline-test-key-at-least-32-bytes', algorithm='HS256', headers={'kid':'key'}))
        self.jwks.get_signing_key_from_jwt.assert_not_called()

    def test_missing_configuration_fails_closed(self):
        configured_verifier.cache_clear()
        try:
            with patch.dict('os.environ', {}, clear=True), self.assertRaises(AuthConfigurationError):
                configured_verifier()
        finally:
            configured_verifier.cache_clear()
