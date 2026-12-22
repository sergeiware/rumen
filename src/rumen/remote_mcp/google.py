from __future__ import annotations

import base64
import hashlib
import os
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlencode

import httpx
import jwt

from rumen.remote_mcp.settings import Settings

GOOGLE_ORIGIN = "https://accounts.google.com"
TOKEN_URL = "https://oauth2.googleapis.com/token"
JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
ISSUERS = (GOOGLE_ORIGIN, "accounts.google.com")
MAX_AGE = re.compile(r'(?:^|,)\s*max-age="?([0-9]+)"?(?:\s*,|\s*$)', re.IGNORECASE)


@dataclass(frozen=True)
class GoogleAttempt:
    state: str
    nonce: str
    verifier: str

    @classmethod
    def create(cls, handle: str) -> GoogleAttempt:
        return cls(
            state=f"{handle}.{secrets.token_urlsafe(32)}",
            nonce=secrets.token_urlsafe(32),
            verifier=secrets.token_urlsafe(32),
        )

    def authorize_url(self, client_id: str | None, redirect_uri: str) -> str:
        digest = hashlib.sha256(self.verifier.encode()).digest()
        challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
        query = urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "scope": "openid email",
                "state": self.state,
                "nonce": self.nonce,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
        return f"{GOOGLE_ORIGIN}/o/oauth2/v2/auth?{query}"


class GoogleIdentity:
    def __init__(self, clock: Callable[[], float], transport: httpx.AsyncBaseTransport | None):
        self.clock = clock
        self.transport = transport
        self.keys: dict[str, jwt.PyJWK] = {}
        self.keys_expire = 0.0

    @staticmethod
    def client_secret(settings: Settings) -> str | None:
        return os.environ.get(settings.google_client_secret_env or "")

    async def _signing_keys(self, client: httpx.AsyncClient) -> dict[str, jwt.PyJWK]:
        if self.clock() >= self.keys_expire:
            response = await client.get(JWKS_URL)
            response.raise_for_status()
            keys = jwt.PyJWKSet.from_dict(response.json()).keys
            self.keys = {
                key.key_id: key
                for key in keys
                if key.key_id
                and key.algorithm_name == "RS256"
                and key.public_key_use in (None, "sig")
            }
            match = MAX_AGE.search(response.headers.get("Cache-Control", ""))
            max_age = int(match.group(1)) if match else 0
            age = int(response.headers.get("Age", "0"))
            self.keys_expire = self.clock() + min(3600, max(0, max_age - max(0, age)))
        return self.keys

    async def verify(
        self, settings: Settings, redirect_uri: str, attempt: GoogleAttempt, code: str
    ) -> tuple[str, str] | None:
        secret = self.client_secret(settings)
        if not secret:
            return None
        try:
            async with httpx.AsyncClient(
                transport=self.transport, trust_env=False, timeout=5, follow_redirects=False
            ) as client:
                response = await client.post(
                    TOKEN_URL,
                    data={
                        "grant_type": "authorization_code",
                        "client_id": settings.google_client_id,
                        "client_secret": secret,
                        "redirect_uri": redirect_uri,
                        "code": code,
                        "code_verifier": attempt.verifier,
                    },
                )
                response.raise_for_status()
                token = response.json()["id_token"]
                if not isinstance(token, str) or len(token) > 16384:
                    return None
                header = jwt.get_unverified_header(token)
                if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
                    return None
                key = (await self._signing_keys(client))[header["kid"]]
            claims = jwt.decode(
                token,
                key.key,
                algorithms=["RS256"],
                audience=settings.google_client_id,
                issuer=ISSUERS,
                options={
                    "strict_aud": True,
                    "require": ["iss", "aud", "exp", "nonce", "sub", "email", "email_verified"],
                },
            )
        except (
            httpx.HTTPError,
            jwt.PyJWTError,
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
        ):
            return None
        if (
            type(claims["exp"]) not in (int, float)
            or claims["nonce"] != attempt.nonce
            or claims["email_verified"] is not True
            or not isinstance(claims["sub"], str)
            or not isinstance(claims["email"], str)
            or claims.get("azp", settings.google_client_id) != settings.google_client_id
        ):
            return None
        return claims["sub"], claims["email"]
