from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote, urlencode, urlsplit

from mcp.server.auth.handlers.authorize import AuthorizationHandler
from mcp.server.auth.handlers.register import RegistrationHandler
from mcp.server.auth.handlers.token import TokenHandler
from mcp.server.auth.middleware.client_auth import ClientAuthenticator
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.server.auth.settings import ClientRegistrationOptions
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from rumen.remote_mcp.google import GoogleAttempt, GoogleIdentity
from rumen.remote_mcp.settings import Settings, _private_file, audit_google_login

SCOPE = "search"
COOKIE = "__Host-rumen-mcp-login"
LOGIN_PATH = "/oauth/login/"
ACCESS_LIFETIME = 300
REFRESH_LIFETIME = 7 * 86400
PKCE = re.compile(r"[A-Za-z0-9._~-]{43,128}")
CHALLENGE = re.compile(r"[A-Za-z0-9_-]{43}")
settings_context: ContextVar[Settings] = ContextVar("remote_mcp_settings")

LOG = logging.getLogger(__name__)
STATE_NAME = "remote-mcp-state.json"
_STATE_LIMIT = 8 * 1024 * 1024


class OwnerIdentity(Protocol):
    async def authenticate(
        self, request: Request, login: Login, settings: Settings
    ) -> str | Response: ...

    def reset(self) -> None: ...


class LoginAttempts:
    def __init__(self, clock: Callable[[], float]) -> None:
        self.clock = clock
        self.reset()

    def reset(self) -> None:
        self.failures = 0
        self.retry_at = 0.0

    def locked(self) -> bool:
        now = self.clock()
        if now >= self.retry_at:
            self.failures = 0
            self.retry_at = now + 60
        return self.failures >= 5

    def reject(self) -> None:
        self.failures += 1
        if self.failures == 5:
            self.retry_at = self.clock() + 60


class PasswordIdentity:
    def __init__(self, clock: Callable[[], float]) -> None:
        self.attempts = LoginAttempts(clock)

    def reset(self) -> None:
        self.attempts.reset()

    @staticmethod
    def _verify(settings: Settings, password: str) -> bool:
        if settings.password_hash is None or len(password) > 1024:
            return False
        salt, expected = (bytes.fromhex(part) for part in settings.password_hash.split(":"))
        actual = hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)

    async def authenticate(
        self, request: Request, login: Login, settings: Settings
    ) -> str | Response:
        if request.method != "POST":
            return _login_page(login)
        if not _urlencoded(request):
            return _login_page(login, "Enter the owner password to continue.", 400)
        form = await request.form()
        if self.attempts.locked():
            return _login_page(login, "Too many attempts. Wait a minute and try again.", 429)
        password = form.get("password")
        if not isinstance(password, str) or not self._verify(settings, password):
            self.attempts.reject()
            return _login_page(login, "The password was incorrect. Try again.", 401)
        self.attempts.failures = 0
        return settings.owner


class RefreshGrant(RefreshToken):
    family: str


@dataclass
class Login:
    client_id: str
    params: AuthorizationParams
    expires_at: float
    google_attempt: GoogleAttempt | None = None


class OAuth:
    """Bounded single-worker OAuth provider for the MCP SDK's endpoint handlers."""

    def __init__(
        self,
        origin: str,
        resource: str,
        clock: Callable[[], float],
        identity: OwnerIdentity,
        google: GoogleIdentity,
    ):
        self.origin = origin
        self.resource = resource
        self.clock = clock
        self.identity = identity
        self.google = google
        self.google_attempts = LoginAttempts(clock)
        self.options = ClientRegistrationOptions(
            enabled=True, valid_scopes=[SCOPE], default_scopes=[SCOPE]
        )
        self.authorization = AuthorizationHandler(self)
        self.registration = RegistrationHandler(self, self.options)
        self.tokens = TokenHandler(self, ClientAuthenticator(self))
        self.generation: bytes | None = None
        self.clients: dict[str, OAuthClientInformationFull] = {}
        self.enrollment_deadlines: dict[str, float] = {}
        self.logins: dict[str, Login] = {}
        self.codes: dict[str, AuthorizationCode] = {}
        self.access: dict[str, AccessToken] = {}
        self.refresh: dict[str, RefreshGrant] = {}
        self.spent_refresh: dict[str, RefreshGrant] = {}
        self.state_path: Path | None = None

    def configure(self, settings: Settings | None) -> None:
        generation = settings.identity_generation if settings is not None else None
        if generation != self.generation:
            self.generation = generation
            self.clients.clear()
            self.enrollment_deadlines.clear()
            self.logins.clear()
            self.codes.clear()
            self.access.clear()
            self.refresh.clear()
            self.spent_refresh.clear()
            self.identity.reset()
            self.google_attempts.reset()
            self.state_path = Path(settings.audit_path).parent / STATE_NAME if settings else None
            self._load()

    def _load(self) -> None:
        """Restore clients and refresh grants saved for this identity generation, so a
        restart does not force every connected app to sign in again."""
        if self.state_path is None or self.generation is None:
            return
        try:
            with (
                _private_file(self.state_path, os.O_RDONLY) as fd,
                os.fdopen(fd, "rb", closefd=False) as handle,
            ):
                raw = json.loads(handle.read(_STATE_LIMIT + 1))
            if raw["generation"] != self.generation.hex():
                return
            now = self.clock()
            clients = {
                item["client_id"]: OAuthClientInformationFull.model_validate(item)
                for item in raw["clients"]
            }
            deadlines = {k: float(v) for k, v in raw["enrollment_deadlines"].items()}
            refresh = {k: RefreshGrant.model_validate(v) for k, v in raw["refresh"].items()}
            spent = {k: RefreshGrant.model_validate(v) for k, v in raw["spent_refresh"].items()}
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            return
        self.clients = {
            key: client for key, client in clients.items() if deadlines.get(key, now + 1) > now
        }
        self.enrollment_deadlines = {k: v for k, v in deadlines.items() if k in self.clients}
        self.refresh = {k: v for k, v in refresh.items() if v.expires_at > now}
        self.spent_refresh = {k: v for k, v in spent.items() if v.expires_at > now}

    def _save(self) -> None:
        if self.state_path is None or self.generation is None:
            return
        record = {
            "generation": self.generation.hex(),
            "clients": [c.model_dump(mode="json") for c in self.clients.values()],
            "enrollment_deadlines": self.enrollment_deadlines,
            "refresh": {k: v.model_dump(mode="json") for k, v in self.refresh.items()},
            "spent_refresh": {k: v.model_dump(mode="json") for k, v in self.spent_refresh.items()},
        }
        temporary = self.state_path.with_name(STATE_NAME + ".tmp")
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(json.dumps(record, separators=(",", ":")).encode())
            os.replace(temporary, self.state_path)
        except OSError:
            LOG.error("remote MCP state could not be saved; apps will reconnect after a restart")

    def _current(self) -> bool:
        return self.generation == settings_context.get().identity_generation

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        if not self._current():
            return None
        deadline = self.enrollment_deadlines.get(client_id)
        if deadline is not None and deadline <= self.clock():
            return None
        return self.clients.get(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        settings = settings_context.get()
        redirects = [str(uri) for uri in client_info.redirect_uris or []]
        if (
            not self._current()
            or not redirects
            or not set(redirects).issubset(settings.redirect_uris)
            or any(urlsplit(uri).netloc == urlsplit(self.origin).netloc for uri in redirects)
            or not set(client_info.grant_types).issubset({"authorization_code", "refresh_token"})
            or client_info.response_types != ["code"]
        ):
            LOG.warning("Remote MCP client registration refused")
            raise RegistrationError("invalid_client_metadata", "Unapproved client settings")
        now = self.clock()
        for client_id, deadline in list(self.enrollment_deadlines.items()):
            if deadline <= now:
                del self.enrollment_deadlines[client_id]
                del self.clients[client_id]
        if len(self.enrollment_deadlines) >= 128 or len(self.clients) >= 512:
            raise RegistrationError("invalid_client_metadata", "Registration capacity reached")
        self.clients[client_info.client_id] = client_info
        self.enrollment_deadlines[client_info.client_id] = now + 900
        self._save()

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        if params.resource != self.resource:
            raise AuthorizeError("invalid_target", "Unknown resource")
        if not self._current() or not CHALLENGE.fullmatch(params.code_challenge):
            raise AuthorizeError("invalid_request", "S256 challenge required")
        now = self.clock()
        self.logins = {key: login for key, login in self.logins.items() if login.expires_at > now}
        if len(self.logins) >= 128:
            raise AuthorizeError("temporarily_unavailable", None)
        handle = secrets.token_urlsafe(32)
        self.logins[handle] = Login(client.client_id, params, now + 180)
        return self.origin + LOGIN_PATH + handle

    @staticmethod
    def _signature(handle: str) -> str:
        return hmac.digest(
            settings_context.get().signing_key, b"login\0" + handle.encode(), "sha256"
        ).hex()

    async def authorization_route(self, request: Request) -> Response:
        params = request.query_params
        if params.get("code_challenge_method") != "S256" or any(
            len(params.getlist(key)) > 1 for key in params
        ):
            return JSONResponse({"error": "invalid_request"}, 400)
        response = await self.authorization.handle(request)
        location = response.headers.get("location", "")
        if location.startswith(self.origin + LOGIN_PATH):
            handle = location.rsplit("/", 1)[1]
            response.set_cookie(
                COOKIE,
                self._signature(handle),
                max_age=180,
                secure=True,
                httponly=True,
                samesite="lax",
            )
        return response

    async def _bound_login(self, request: Request, handle: str) -> Login | None:
        login = self.logins.get(handle)
        cookie = request.cookies.get(COOKIE, "")
        if (
            not self._current()
            or login is None
            or login.expires_at <= self.clock()
            or await self.get_client(login.client_id) is None
            or not cookie.isascii()
            or not hmac.compare_digest(cookie, self._signature(handle))
        ):
            return None
        return login

    async def login_route(self, request: Request) -> Response:
        handle = request.path_params["handle"]
        login = await self._bound_login(request, handle)
        if login is None:
            return _expired_login()
        settings = settings_context.get()
        if settings.login == "google":
            if request.method != "POST":
                return _login_page(login, mode="google")
            if self.google_attempts.locked():
                return _locked_login(login)
            if not self.google.client_secret(settings):
                return _login_page(login, "Google sign-in is unavailable.", 503, mode="google")
            attempt = login.google_attempt = GoogleAttempt.create(handle)
            return RedirectResponse(
                attempt.authorize_url(
                    settings.google_client_id, self.origin + settings.google_redirect_path
                ),
                303,
            )

        result = await self.identity.authenticate(request, login, settings)
        if isinstance(result, Response):
            return result
        if self.logins.get(handle) is not login:
            return _expired_login()
        if result != settings.owner:
            return _login_page(None, "This account cannot connect to Rumen.", 403)
        return await self._complete_login(self.logins.pop(handle), settings)

    async def google_callback(self, request: Request) -> Response:
        settings = settings_context.get()
        params = request.query_params
        state = params.get("state", "")
        handle = state.partition(".")[0]
        login = await self._bound_login(request, handle)
        attempt = login.google_attempt if login else None
        if (
            login is None
            or attempt is None
            or not state.isascii()
            or not hmac.compare_digest(state, attempt.state)
            or any(len(params.getlist(key)) > 1 for key in params)
        ):
            return _expired_login()

        self.logins.pop(handle)
        if self.google_attempts.locked():
            self._audit_google(settings, "rate_limited")
            return _locked_login(None)
        code = params.get("code", "")
        account = None
        if code and len(code) <= 4096 and "error" not in params:
            account = await self.google.verify(
                settings, self.origin + settings.google_redirect_path, attempt, code
            )
        if not self._current() or login.expires_at <= self.clock():
            return _expired_login()
        if self.google_attempts.locked():
            self._audit_google(settings, "rate_limited")
            return _locked_login(None)
        if account is None:
            self.google_attempts.reject()
            self._audit_google(settings, "verification_failed")
            return _login_page(
                None, "Google sign-in could not be verified. Reconnect from your app.", 403
            )
        if account != (settings.google_allowed_sub, settings.google_allowed_email):
            self.google_attempts.reject()
            self._audit_google(settings, "account_refused", account[1])
            return _login_page(None, "This account cannot connect to Rumen.", 403)

        self.google_attempts.failures = 0
        return await self._complete_login(login, settings)

    def _audit_google(self, settings: Settings, decision: str, account: str = "") -> None:
        try:
            audit_google_login(settings, self.clock(), decision, account)
        except (ValueError, OSError):
            LOG.error("Remote MCP Google login audit append failed")

    async def _complete_login(self, login: Login, settings: Settings) -> Response:
        now = self.clock()
        if now >= login.expires_at or await self.get_client(login.client_id) is None:
            return _expired_login()
        self.enrollment_deadlines.pop(login.client_id, None)
        self._save()
        self.codes = {key: code for key, code in self.codes.items() if code.expires_at > now}
        if len(self.codes) >= 128:
            return _login_page(None, "Search is busy. Reconnect from your app.", 503)
        params = login.params
        code = secrets.token_urlsafe(32)
        self.codes[code] = AuthorizationCode(
            code=code,
            scopes=[SCOPE],
            expires_at=now + 60,
            client_id=login.client_id,
            code_challenge=params.code_challenge,
            redirect_uri=params.redirect_uri,
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
            resource=self.resource,
            subject=settings.owner,
        )
        response = RedirectResponse(
            construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state),
            303,
        )
        response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="lax")
        return response

    async def token_route(self, request: Request) -> Response:
        if not _urlencoded(request):
            return JSONResponse({"error": "invalid_request"}, 400)
        form = await request.form()
        if any(len(form.getlist(key)) > 1 for key in form):
            return JSONResponse({"error": "invalid_request"}, 400)
        if form.get("grant_type") == "authorization_code":
            verifier = form.get("code_verifier")
            if not isinstance(verifier, str) or not PKCE.fullmatch(verifier):
                return JSONResponse({"error": "invalid_grant"}, 400)
            if form.get("resource") != self.resource:
                return JSONResponse({"error": "invalid_target"}, 400)
        elif "resource" in form and form["resource"] != self.resource:
            return JSONResponse({"error": "invalid_target"}, 400)
        authorization = request.headers.get("authorization", "")
        if "client_id" not in form and authorization.startswith("Basic "):
            try:
                decoded = base64.b64decode(authorization[6:], validate=True).decode()
                client_id, separator, _ = decoded.partition(":")
                if not separator or not client_id:
                    raise ValueError
            except (binascii.Error, ValueError):
                return JSONResponse({"error": "invalid_client"}, 401)
            payload = urlencode([*form.multi_items(), ("client_id", unquote(client_id))]).encode()

            async def receive():
                return {"type": "http.request", "body": payload}

            request = Request(request.scope, receive)
        return await self.tokens.handle(request)

    async def load_authorization_code(self, client, code: str) -> AuthorizationCode | None:
        grant = self.codes.get(code)
        if self._current() and grant and grant.expires_at > self.clock():
            return grant
        return None

    async def exchange_authorization_code(self, client, code: AuthorizationCode) -> OAuthToken:
        if not self._current() or self.codes.pop(code.code, None) is not code:
            raise TokenError("invalid_grant", None)
        family = secrets.token_urlsafe(32) if "refresh_token" in client.grant_types else None
        token = self._issue(client.client_id, family, int(self.clock()) + REFRESH_LIFETIME)
        self._save()
        return token

    async def load_refresh_token(self, client, refresh_token: str) -> RefreshGrant | None:
        if not self._current():
            return None
        spent = self.spent_refresh.get(refresh_token)
        if spent and spent.client_id == client.client_id and spent.expires_at > self.clock():
            self.refresh = {
                key: grant for key, grant in self.refresh.items() if grant.family != spent.family
            }
            self.access = {
                key: grant
                for key, grant in self.access.items()
                if (grant.claims or {}).get("family") != spent.family
            }
            self._save()
            return None
        grant = self.refresh.get(refresh_token)
        return grant if grant and grant.expires_at > self.clock() else None

    async def exchange_refresh_token(
        self, client, refresh: RefreshGrant, scopes: list[str]
    ) -> OAuthToken:
        if not self._current() or self.refresh.pop(refresh.token, None) is not refresh:
            raise TokenError("invalid_grant", None)
        self.spent_refresh[refresh.token] = refresh
        token = self._issue(client.client_id, refresh.family, refresh.expires_at)
        self._save()
        return token

    def _issue(self, client_id: str, family: str | None, deadline: int) -> OAuthToken:
        now = self.clock()
        for store in (self.access, self.refresh, self.spent_refresh):
            for key in [key for key, grant in store.items() if grant.expires_at <= now]:
                del store[key]
        if len(self.access) >= 512 or len(self.refresh) + len(self.spent_refresh) >= 8192:
            raise TokenError("invalid_grant", "Grant capacity reached")
        access = secrets.token_urlsafe(32)
        claims = {
            "client_id": client_id,
            "scopes": [SCOPE],
            "resource": self.resource,
            "subject": settings_context.get().owner,
        }
        self.access[access] = AccessToken(
            token=access, expires_at=int(now) + ACCESS_LIFETIME, claims={"family": family}, **claims
        )
        refresh = None
        if family is not None:
            refresh = secrets.token_urlsafe(32)
            self.refresh[refresh] = RefreshGrant(
                token=refresh, expires_at=deadline, family=family, **claims
            )
        return OAuthToken(
            access_token=access, refresh_token=refresh, expires_in=ACCESS_LIFETIME, scope=SCOPE
        )

    async def load_access_token(self, token: str) -> AccessToken | None:
        grant = self.access.get(token)
        if (
            self._current()
            and grant is not None
            and grant.expires_at > self.clock()
            and grant.resource == self.resource
            and grant.subject == settings_context.get().owner
            and grant.scopes == [SCOPE]
        ):
            return grant
        return None

    async def revoke_token(self, token: AccessToken | RefreshGrant) -> None:
        self.access.pop(token.token, None)
        self.refresh.pop(token.token, None)
        self._save()


def _urlencoded(request: Request) -> bool:
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    return media_type == "application/x-www-form-urlencoded"


def _expired_login() -> Response:
    return _login_page(None, "This connection request expired. Reconnect from your app.", 400)


def _locked_login(login: Login | None) -> Response:
    return _login_page(login, "Too many attempts. Wait a minute and try again.", 429, mode="google")


def _login_page(
    login: Login | None, message: str = "", status: int = 200, *, mode: str = "password"
) -> Response:
    prompt = controls = ""
    if login is not None:
        host = escape(urlsplit(str(login.params.redirect_uri)).netloc)
        prompt = f"<p>Allow <strong>{host}</strong> to search your saved items.</p>"
        if mode == "google":
            controls = (
                '<form method="post"><button type="submit">Sign in with Google</button></form>'
            )
        else:
            controls = """<form method="post">
<label for="password">Owner password</label>
<input id="password" name="password" type="password" autocomplete="current-password" maxlength="1024" required>
<button type="submit">Allow search</button>
</form>"""
    alert = f'<p role="alert">{escape(message)}</p>' if message else ""
    return HTMLResponse(
        f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Connect Rumen</title>
<style>
body {{ color: #172825; background: #f1f5f1; font: 1rem/1.55 system-ui; margin: 0; padding: 8vh 1rem; }}
main {{ max-width: 27rem; margin: auto; background: white; border: 1px solid #ccd9d2;
        border-radius: .75rem; padding: clamp(1.25rem, 5vw, 2.5rem); }}
h1 {{ font-size: 1.65rem; line-height: 1.2; margin: 0 0 1rem; }}
label {{ font-weight: 600; }}
input, button {{ box-sizing: border-box; font: inherit; width: 100%; border-radius: .35rem; padding: .65rem; }}
input {{ border: 1px solid #667b72; margin: .35rem 0 1rem; }}
button {{ background: #174d3d; border: 1px solid #174d3d; color: white; font-weight: 600; cursor: pointer; }}
[role=alert] {{ color: #8e2323; }}
:focus-visible {{ outline: 3px solid #316aa0; outline-offset: 2px; }}
</style>
<main>
<h1>Connect Rumen</h1>
{prompt}
{alert}
{controls}
</main>
</html>""",
        status_code=status,
        headers={"Retry-After": "60"} if status == 429 else None,
    )
