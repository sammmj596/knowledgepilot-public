"""Cognito access-token verification. No bypass for unconfigured installs."""
from __future__ import annotations

from functools import lru_cache
import os
import re

import jwt


class AuthenticationError(ValueError):
    pass


class AuthConfigurationError(RuntimeError):
    pass


class CognitoVerifier:
    def __init__(self, issuer: str, client_id: str, *, jwks_client=None):
        self.issuer = issuer
        self.client_id = client_id
        self.jwks = jwks_client or jwt.PyJWKClient(
            issuer + '/.well-known/jwks.json', cache_jwk_set=True, lifespan=300, timeout=5,
        )

    def __call__(self, token: str) -> str:
        try:
            header = jwt.get_unverified_header(token)
            if header.get('alg') != 'RS256' or not header.get('kid'):
                raise AuthenticationError('Invalid access token')
            key = self.jwks.get_signing_key_from_jwt(token).key
            claims = jwt.decode(
                token, key, algorithms=['RS256'], issuer=self.issuer,
                options={'require': ['exp', 'iat', 'iss', 'sub', 'client_id', 'token_use'],
                         'verify_aud': False},
            )
            if claims['token_use'] != 'access' or claims['client_id'] != self.client_id:
                raise AuthenticationError('Invalid access token')
            return require_owner(claims['sub'])
        except (jwt.PyJWTError, ValueError, TypeError, KeyError) as exc:
            raise AuthenticationError('Invalid or expired access token') from exc


def require_owner(owner_id: str) -> str:
    if not isinstance(owner_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', owner_id):
        raise ValueError('A verified owner is required')
    return owner_id


def owner_filter(owner_id: str) -> dict:
    return {'term': {'metadata.owner_id.keyword': require_owner(owner_id)}}


@lru_cache(maxsize=1)
def configured_verifier() -> CognitoVerifier:
    region = os.environ.get('COGNITO_REGION', 'us-west-1')
    pool = os.environ.get('COGNITO_USER_POOL_ID', '')
    client = os.environ.get('COGNITO_CLIENT_ID', '')
    if not re.fullmatch(r'[a-z]{2}(?:-[a-z]+)+-\d', region) or not re.fullmatch(
        re.escape(region) + r'_[A-Za-z0-9]+', pool
    ) or not re.fullmatch(r'[a-z0-9]+', client):
        raise AuthConfigurationError('Cognito is not configured')
    issuer = f'https://cognito-idp.{region}.amazonaws.com/{pool}'
    return CognitoVerifier(issuer, client)


def verify_access_token(token: str) -> str:
    return configured_verifier()(token)
