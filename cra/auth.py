"""Google-only authentication for the CRA assistant (Python 3.11+ stdlib only).

Complete sign-in path with no password support anywhere: Google OAuth 2.0
Authorization Code + PKCE (S256) + ``state``; code exchange through an
injectable transport; RS256 ``id_token`` verification against Google's JWKS
plus full claim validation through an injectable verifier; user upsert keyed
by Google ``sub``; server-side sessions (only the token hash is stored) in an
HttpOnly cookie, with idle/absolute expiry, sliding renewal, rotation,
revocation and rate limiting. Password entry points exist only to refuse.
"""

from __future__ import annotations

import base64, hashlib, hmac, json, logging, os, re, secrets, threading, time, uuid
import urllib.error, urllib.parse, urllib.request
from dataclasses import dataclass, field, replace
from email.utils import formatdate
from typing import Any, Callable, Mapping, Optional, Protocol

__all__ = ["AuthError", "ConfigError", "OAuthError", "StateError", "TokenExchangeError",
    "IdTokenError", "AccountConflictError", "SessionError", "RateLimitError",
    "PasswordAuthDisabledError", "GoogleOAuthConfig", "User", "InMemoryUserStore",
    "Session", "IssuedSession", "SessionManager", "RateLimiter", "StateStore",
    "PendingAuthorization", "AuthorizationRequest", "AuthResult", "UrllibTokenTransport",
    "GoogleIdTokenVerifier", "GoogleAuthService", "generate_code_verifier",
    "code_challenge_for", "validate_redirect_after", "validate_id_token_claims",
    "build_session_cookie", "build_clear_cookie", "parse_cookies",
    "extract_session_token", "login_with_password", "register_with_password"]

logger = logging.getLogger("cra.auth")

Clock = Callable[[], float]

GOOGLE_AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_JWKS_URI = "https://www.googleapis.com/oauth2/v3/certs"
GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")
_ALLOWED_SCOPES = frozenset({"openid", "email", "profile"})
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_COOKIE_NAME_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+\-.^_`|~]+$")
_SESSION_TOKEN_RE = re.compile(r"^cra_[A-Za-z0-9_\-]{40,128}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DOMAIN_RE = re.compile(r"^[a-z0-9]([a-z0-9\-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9\-]*[a-z0-9])?)+$")

# Errors

class AuthError(Exception): """Base class for every authentication failure raised here."""

class ConfigError(AuthError): """The OAuth configuration is missing or invalid."""

class OAuthError(AuthError): """The OAuth flow failed (bad callback, provider error, ...)."""

class StateError(OAuthError): """The ``state`` value is unknown, expired, or already used (CSRF guard)."""

class TokenExchangeError(OAuthError): """Exchanging the authorization code at the token endpoint failed."""

class IdTokenError(OAuthError): """The ``id_token`` signature or claims did not validate."""

class AccountConflictError(AuthError): """A Google identity collides with a different existing account."""

class SessionError(AuthError): """A session operation was invalid (e.g. unknown user id)."""

class PasswordAuthDisabledError(AuthError): """Password authentication does not exist in this system, by design."""

class RateLimitError(AuthError):
    """Too many sign-in attempts; ``retry_after`` is in seconds."""
    def __init__(self, message: str, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = max(0.0, float(retry_after))

# Configuration

def _check_url(value: str, field_name: str, *, allow_local_http: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name} must be a non-empty URL string")
    value = value.strip()
    parts = urllib.parse.urlsplit(value)
    if parts.fragment: raise ConfigError(f"{field_name} must not contain a fragment")
    if parts.username or parts.password: raise ConfigError(f"{field_name} must not contain credentials")
    if not parts.hostname: raise ConfigError(f"{field_name} must contain a host")
    if parts.scheme == "https": return value
    if allow_local_http and parts.scheme == "http" and parts.hostname in _LOCAL_HOSTS: return value
    raise ConfigError(f"{field_name} must use https (http only for localhost)")

def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{field_name} must be a positive integer")
    return value

@dataclass(frozen=True)
class GoogleOAuthConfig:
    """Validated Google sign-in configuration; the secret is kept out of repr/logs."""
    client_id: str
    client_secret: str = field(repr=False)
    redirect_uri: str
    scopes: tuple[str, ...] = ("openid", "email", "profile")
    authorization_endpoint: str = GOOGLE_AUTHORIZATION_ENDPOINT
    token_endpoint: str = GOOGLE_TOKEN_ENDPOINT; jwks_uri: str = GOOGLE_JWKS_URI
    issuers: tuple[str, ...] = GOOGLE_ISSUERS
    session_ttl_seconds: int = 7 * 24 * 3600; session_idle_seconds: int = 24 * 3600
    session_absolute_seconds: int = 30 * 24 * 3600; state_ttl_seconds: int = 600
    cookie_name: str = "cra_session"; cookie_secure: bool = True
    cookie_samesite: str = "Lax"; cookie_path: str = "/"
    allowed_hosted_domains: tuple[str, ...] = (); allowed_emails: tuple[str, ...] = ()
    clock_skew_seconds: int = 60; http_timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        if not isinstance(self.client_id, str) or not self.client_id.strip():
            raise ConfigError("client_id must be a non-empty string")
        if not isinstance(self.client_secret, str) or not self.client_secret:
            raise ConfigError("client_secret must be a non-empty string")
        object.__setattr__(self, "client_id", self.client_id.strip())
        object.__setattr__(
            self, "redirect_uri",
            _check_url(self.redirect_uri, "redirect_uri", allow_local_http=True))
        object.__setattr__(
            self, "authorization_endpoint",
            _check_url(self.authorization_endpoint, "authorization_endpoint"))
        object.__setattr__(self, "token_endpoint", _check_url(self.token_endpoint, "token_endpoint"))
        object.__setattr__(self, "jwks_uri", _check_url(self.jwks_uri, "jwks_uri"))

        scopes = tuple(dict.fromkeys(s.strip() for s in self.scopes if s and s.strip()))
        if "openid" not in scopes: raise ConfigError("scopes must include 'openid'")
        unknown = set(scopes) - _ALLOWED_SCOPES
        if unknown:
            raise ConfigError(
                f"unsupported scopes {sorted(unknown)}; only openid/email/profile "
                "are allowed for sign-in")
        object.__setattr__(self, "scopes", scopes)

        if not self.issuers or any(not isinstance(i, str) or not i for i in self.issuers):
            raise ConfigError("issuers must be a non-empty tuple of strings")

        _positive_int(self.session_ttl_seconds, "session_ttl_seconds")
        _positive_int(self.session_idle_seconds, "session_idle_seconds")
        _positive_int(self.session_absolute_seconds, "session_absolute_seconds")
        _positive_int(self.state_ttl_seconds, "state_ttl_seconds")
        if self.session_ttl_seconds > self.session_absolute_seconds:
            raise ConfigError("session_ttl_seconds must not exceed session_absolute_seconds")
        if self.session_idle_seconds > self.session_absolute_seconds:
            raise ConfigError("session_idle_seconds must not exceed session_absolute_seconds")
        if isinstance(self.clock_skew_seconds, bool) or \
                not isinstance(self.clock_skew_seconds, int) or self.clock_skew_seconds < 0:
            raise ConfigError("clock_skew_seconds must be a non-negative integer")
        if not isinstance(self.http_timeout_seconds, (int, float)) or \
                isinstance(self.http_timeout_seconds, bool) or self.http_timeout_seconds <= 0:
            raise ConfigError("http_timeout_seconds must be positive")

        if not _COOKIE_NAME_RE.match(self.cookie_name or ""):
            raise ConfigError("cookie_name contains invalid characters")
        if self.cookie_samesite not in ("Lax", "Strict"):
            raise ConfigError(
                "cookie_samesite must be 'Lax' or 'Strict' "
                "(Lax is required for the OAuth redirect back to us)")
        if not self.cookie_path.startswith("/") or any(c in self.cookie_path for c in ";\r\n"):
            raise ConfigError("cookie_path must be an absolute path without separators")

        domains = tuple(dict.fromkeys(
            d.strip().lower() for d in self.allowed_hosted_domains if d and d.strip()))
        for domain in domains:
            if not _DOMAIN_RE.match(domain): raise ConfigError(f"invalid allowed hosted domain: {domain!r}")
        object.__setattr__(self, "allowed_hosted_domains", domains)

        emails = tuple(dict.fromkeys(e.strip().lower() for e in self.allowed_emails if e and e.strip()))
        for email in emails:
            if not _EMAIL_RE.match(email): raise ConfigError(f"invalid allowed email: {email!r}")
        object.__setattr__(self, "allowed_emails", emails)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "GoogleOAuthConfig":
        """Build from env: required GOOGLE_CLIENT_ID/GOOGLE_CLIENT_SECRET/GOOGLE_REDIRECT_URI;
        optional GOOGLE_OAUTH_SCOPES, CRA_ALLOWED_HOSTED_DOMAINS, CRA_ALLOWED_EMAILS,
        CRA_SESSION_TTL_SECONDS, CRA_SESSION_IDLE_SECONDS, CRA_COOKIE_SECURE, CRA_COOKIE_NAME."""
        source: Mapping[str, str] = os.environ if env is None else env
        required = ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REDIRECT_URI")
        missing = [name for name in required if not (source.get(name) or "").strip()]
        if missing: raise ConfigError("missing required environment variables: " + ", ".join(missing))

        def split_list(name: str) -> tuple[str, ...]:
            raw = source.get(name) or ""
            return tuple(p for p in re.split(r"[\s,]+", raw.strip()) if p)

        def parse_int(name: str, default: int) -> int:
            raw = (source.get(name) or "").strip()
            if not raw: return default
            try:
                return int(raw)
            except ValueError:
                raise ConfigError(f"{name} must be an integer, got {raw!r}") from None

        def parse_bool(name: str, default: bool) -> bool:
            raw = (source.get(name) or "").strip().lower()
            if not raw: return default
            if raw in ("1", "true", "yes", "on"): return True
            if raw in ("0", "false", "no", "off"): return False
            raise ConfigError(f"{name} must be a boolean, got {raw!r}")

        kwargs: dict[str, Any] = {}
        scopes = split_list("GOOGLE_OAUTH_SCOPES")
        if scopes: kwargs["scopes"] = scopes
        cookie_name = (source.get("CRA_COOKIE_NAME") or "").strip()
        if cookie_name: kwargs["cookie_name"] = cookie_name
        return cls(client_id=source["GOOGLE_CLIENT_ID"].strip(),
            client_secret=source["GOOGLE_CLIENT_SECRET"],
            redirect_uri=source["GOOGLE_REDIRECT_URI"].strip(),
            allowed_hosted_domains=split_list("CRA_ALLOWED_HOSTED_DOMAINS"),
            allowed_emails=split_list("CRA_ALLOWED_EMAILS"),
            session_ttl_seconds=parse_int("CRA_SESSION_TTL_SECONDS", 7 * 24 * 3600),
            session_idle_seconds=parse_int("CRA_SESSION_IDLE_SECONDS", 24 * 3600),
            cookie_secure=parse_bool("CRA_COOKIE_SECURE", True),
            **kwargs,
        )

# PKCE, redirect validation, pending-authorization (state) store

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

def _b64url_decode(text: str) -> bytes:
    if not isinstance(text, str) or not re.fullmatch(r"[A-Za-z0-9_\-]*", text):
        raise IdTokenError("invalid base64url encoding")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))

def generate_code_verifier() -> str:
    """Return a fresh PKCE code verifier (RFC 7636, 43-128 chars)."""
    return secrets.token_urlsafe(64)  # 86 chars, unreserved alphabet only

def code_challenge_for(code_verifier: str) -> str:
    """S256 code challenge for a verifier."""
    if not isinstance(code_verifier, str) or not (43 <= len(code_verifier) <= 128) or \
            not re.fullmatch(r"[A-Za-z0-9\-._~]+", code_verifier):
        raise OAuthError("invalid PKCE code verifier")
    return _b64url_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())

def validate_redirect_after(value: Optional[str]) -> str:
    """Validate a post-login redirect: local paths only, never an open redirect."""
    if value is None or value == "": return "/"
    if not isinstance(value, str) or len(value) > 512:
        raise OAuthError("redirect_after must be a short local path")
    if not value.startswith("/") or value.startswith("//") or "\\" in value:
        raise OAuthError("redirect_after must be a local path starting with '/'")
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        raise OAuthError("redirect_after contains control characters")
    return value

def _hash_value(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

@dataclass
class PendingAuthorization:
    """One in-flight authorization request, keyed by the hash of ``state``."""
    state_hash: str; redirect_after: str
    code_verifier: str = field(repr=False); nonce: str = field(repr=False)
    created_at: float = 0.0; expires_at: float = 0.0

class StateStore:
    """Thread-safe single-use expiring ``state`` store; only state hashes are kept, so a store dump
    reveals no usable state. Consuming removes the entry either way."""
    def __init__(self, ttl_seconds: int = 600, clock: Clock = time.time, max_pending: int = 10_000) -> None:
        if ttl_seconds <= 0 or max_pending <= 0:
            raise ConfigError("state ttl and capacity must be positive")
        self._ttl, self._clock, self._max_pending = ttl_seconds, clock, max_pending
        self._lock = threading.Lock()
        self._pending: dict[str, PendingAuthorization] = {}

    def create(self, redirect_after: str = "/") -> tuple[str, PendingAuthorization]:
        """Create a pending authorization; returns ``(state, pending)``."""
        now = self._clock()
        state = secrets.token_urlsafe(32)
        pending = PendingAuthorization(state_hash=_hash_value(state),
            code_verifier=generate_code_verifier(), nonce=secrets.token_urlsafe(32),
            redirect_after=validate_redirect_after(redirect_after),
            created_at=now, expires_at=now + self._ttl)
        with self._lock:
            self._prune_locked(now)
            if len(self._pending) >= self._max_pending:
                raise OAuthError("too many pending sign-in attempts, try again shortly")
            self._pending[pending.state_hash] = pending
        return state, pending

    def consume(self, state: str) -> PendingAuthorization:
        """Return and delete the pending authorization for ``state``."""
        if not isinstance(state, str) or not state or len(state) > 512:
            raise StateError("missing or malformed state")
        now = self._clock()
        with self._lock: pending = self._pending.pop(_hash_value(state), None)
        if pending is None: raise StateError("unknown or already-used state")
        if now > pending.expires_at: raise StateError("state has expired, please start sign-in again")
        return pending

    def prune(self) -> int:
        with self._lock: return self._prune_locked(self._clock())

    def _prune_locked(self, now: float) -> int:
        expired = [k for k, p in self._pending.items() if now > p.expires_at]
        for key in expired: del self._pending[key]
        return len(expired)

    def __len__(self) -> int:
        with self._lock: return len(self._pending)

# Rate limiting

class RateLimiter:
    """Sliding-window limiter keyed by an opaque client key (e.g. IP), stored hashed."""
    def __init__(self, max_attempts: int = 10, window_seconds: int = 600, clock: Clock = time.time) -> None:
        if max_attempts <= 0 or window_seconds <= 0: raise ConfigError("rate limit values must be positive")
        self._max, self._window, self._clock = max_attempts, window_seconds, clock
        self._lock = threading.Lock()
        self._hits: dict[str, list[float]] = {}

    def _recent_locked(self, key_hash: str, now: float) -> list[float]:
        hits = [t for t in self._hits.get(key_hash, []) if now - t < self._window]
        if hits: self._hits[key_hash] = hits
        else:
            self._hits.pop(key_hash, None)
        return hits

    def check(self, key: str) -> None:
        """Raise :class:`RateLimitError` if ``key`` is over the limit."""
        now = self._clock()
        with self._lock:
            hits = self._recent_locked(_hash_value(str(key)), now)
            if len(hits) >= self._max:
                raise RateLimitError(
                    "too many sign-in attempts, please wait and try again",
                    retry_after=self._window - (now - hits[0]))

    def record(self, key: str) -> None:
        now = self._clock()
        key_hash = _hash_value(str(key))
        with self._lock:
            hits = self._recent_locked(key_hash, now)
            hits.append(now)
            self._hits[key_hash] = hits

    def reset(self, key: str) -> None:
        with self._lock: self._hits.pop(_hash_value(str(key)), None)

    def attempts(self, key: str) -> int:
        with self._lock: return len(self._recent_locked(_hash_value(str(key)), self._clock()))

# Users

@dataclass
class User:
    """A signed-in user. Note the absence of any password field."""
    id: str; google_sub: str; email: str; email_verified: bool
    name: Optional[str]; picture: Optional[str]; hosted_domain: Optional[str]
    created_at: float; updated_at: float; last_login_at: float; login_count: int

    def to_public_dict(self) -> dict[str, Any]:
        return {"id": self.id, "email": self.email, "name": self.name,
                "picture": self.picture, "hosted_domain": self.hosted_domain,
                "login_count": self.login_count}

def _clean_optional_text(value: Any, max_length: int = 200) -> Optional[str]:
    if not isinstance(value, str): return None
    cleaned = "".join(c for c in value.strip() if ord(c) >= 0x20 and ord(c) != 0x7F)
    return cleaned[:max_length] or None

def _clean_picture(value: Any) -> Optional[str]:
    if not isinstance(value, str) or len(value) > 2048: return None
    parts = urllib.parse.urlsplit(value)
    if parts.scheme != "https" or not parts.hostname: return None
    return value

class InMemoryUserStore:
    """Thread-safe user store keyed by Google ``sub``; callers receive copies. This interface is
    the seam for a future database-backed store."""
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_id: dict[str, User] = {}
        self._id_by_sub: dict[str, str] = {}
        self._id_by_email: dict[str, str] = {}

    def get_by_id(self, user_id: str) -> Optional[User]:
        with self._lock:
            user = self._by_id.get(user_id)
            return replace(user) if user else None

    def get_by_sub(self, google_sub: str) -> Optional[User]:
        with self._lock:
            user_id = self._id_by_sub.get(google_sub)
            user = self._by_id.get(user_id) if user_id else None
            return replace(user) if user else None

    def get_by_email(self, email: str) -> Optional[User]:
        with self._lock:
            user_id = self._id_by_email.get((email or "").strip().lower())
            user = self._by_id.get(user_id) if user_id else None
            return replace(user) if user else None

    def upsert_from_claims(self, claims: Mapping[str, Any], now: float) -> tuple[User, bool]:
        """Create or update the user for validated claims; returns (user, created). Raises
        AccountConflictError if the verified email belongs to a different Google sub
        (account-takeover guard)."""
        sub = str(claims["sub"])
        email = str(claims["email"]).strip().lower()
        name = _clean_optional_text(claims.get("name"))
        picture = _clean_picture(claims.get("picture"))
        hosted = _clean_optional_text(claims.get("hd"), 255)
        with self._lock:
            owner_of_email = self._id_by_email.get(email)
            existing_id = self._id_by_sub.get(sub)
            if owner_of_email is not None and owner_of_email != existing_id:
                raise AccountConflictError("this email is already linked to a different Google account")
            if existing_id is None:
                user = User(
                    id=uuid.uuid4().hex, google_sub=sub, email=email,
                    email_verified=True, name=name, picture=picture,
                    hosted_domain=hosted.lower() if hosted else None,
                    created_at=now, updated_at=now, last_login_at=now,
                    login_count=1)
                self._by_id[user.id] = user
                self._id_by_sub[sub] = user.id
                self._id_by_email[email] = user.id
                return replace(user), True
            user = self._by_id[existing_id]
            if user.email != email:
                self._id_by_email.pop(user.email, None)
                self._id_by_email[email] = user.id
                user.email = email
            if name is not None: user.name = name
            if picture is not None: user.picture = picture
            user.hosted_domain = hosted.lower() if hosted else None
            user.email_verified = True
            user.updated_at = now
            user.last_login_at = now
            user.login_count += 1
            return replace(user), False

    def __len__(self) -> int:
        with self._lock: return len(self._by_id)

# id_token claim validation (shared by the real verifier and the service)

def validate_id_token_claims(claims: Mapping[str, Any],
                             config: GoogleOAuthConfig,
                             *, nonce: Optional[str], now: float) -> dict[str, Any]:
    """Validate id_token claims (iss/aud/azp/exp/iat/sub/verified email/nonce/allowlists) and
    return them as a dict. The service re-runs this even after verifier checks, so an injected
    verifier cannot smuggle bad claims through."""
    if not isinstance(claims, Mapping): raise IdTokenError("id_token claims are not an object")
    skew = config.clock_skew_seconds

    issuer = claims.get("iss")
    if issuer not in config.issuers: raise IdTokenError(f"unexpected id_token issuer: {issuer!r}")

    audience = claims.get("aud")
    audiences = audience if isinstance(audience, (list, tuple)) else [audience]
    if config.client_id not in audiences:
        raise IdTokenError("id_token audience does not match this application")
    azp = claims.get("azp")
    if azp is not None and azp != config.client_id:
        raise IdTokenError("id_token authorized party does not match")

    exp = claims.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        raise IdTokenError("id_token is missing a numeric exp claim")
    if now > float(exp) + skew: raise IdTokenError("id_token has expired")
    iat = claims.get("iat")
    if iat is not None:
        if isinstance(iat, bool) or not isinstance(iat, (int, float)):
            raise IdTokenError("id_token iat claim is not numeric")
        if float(iat) > now + skew: raise IdTokenError("id_token was issued in the future")

    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub.strip() or len(sub) > 255:
        raise IdTokenError("id_token is missing a valid sub claim")

    email = claims.get("email")
    if not isinstance(email, str) or not _EMAIL_RE.match(email.strip()):
        raise IdTokenError("id_token is missing a valid email claim")
    email = email.strip().lower()
    verified = claims.get("email_verified")
    if verified is not True and verified != "true":
        raise IdTokenError("Google account email is not verified")

    if nonce is not None:
        claim_nonce = claims.get("nonce")
        if not isinstance(claim_nonce, str) or not hmac.compare_digest(claim_nonce, nonce):
            raise IdTokenError("id_token nonce does not match this sign-in attempt")

    hosted = claims.get("hd")
    if hosted is not None and not isinstance(hosted, str):
        raise IdTokenError("id_token hd claim is malformed")
    if config.allowed_hosted_domains:
        if not hosted or hosted.strip().lower() not in config.allowed_hosted_domains:
            raise IdTokenError("this Google Workspace domain is not allowed here")
    if config.allowed_emails and email not in config.allowed_emails:
        raise IdTokenError("this email address is not allowed here")

    result = dict(claims)
    result["email"] = email
    result["email_verified"] = True
    return result

# Server-side sessions

@dataclass
class Session:
    """A server-side session record. Only the token hash is stored."""
    id: str; user_id: str; token_hash: str = field(repr=False)
    created_at: float = 0.0; expires_at: float = 0.0; last_seen_at: float = 0.0
    revoked_at: Optional[float] = None
    user_agent_hash: Optional[str] = field(default=None, repr=False)
    ip_hash: Optional[str] = field(default=None, repr=False)

    @property
    def is_revoked(self) -> bool:
        return self.revoked_at is not None

@dataclass(frozen=True)
class IssuedSession:
    """A newly created session plus its one-time-visible raw token."""
    token: str = field(repr=False); session: Session

class SessionManager:
    """Create/validate/renew/rotate/revoke opaque sessions. The raw token (256 bits) is shown once;
    only its SHA-256 hash is stored. Sessions die at idle timeout, (renewable) expiry, or the
    absolute cap; validation slides expiry once half the TTL elapsed, never past the cap."""
    def __init__(self, ttl_seconds: int = 7 * 24 * 3600,
                 idle_seconds: int = 24 * 3600,
                 absolute_seconds: int = 30 * 24 * 3600,
                 clock: Clock = time.time,
                 max_sessions_per_user: int = 10) -> None:
        for name, value in (("ttl_seconds", ttl_seconds),
                            ("idle_seconds", idle_seconds),
                            ("absolute_seconds", absolute_seconds),
                            ("max_sessions_per_user", max_sessions_per_user)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ConfigError(f"{name} must be a positive integer")
        if ttl_seconds > absolute_seconds: raise ConfigError("ttl_seconds must not exceed absolute_seconds")
        self._ttl, self._idle, self._absolute = ttl_seconds, idle_seconds, absolute_seconds
        self._clock, self._max_per_user = clock, max_sessions_per_user
        self._lock = threading.Lock()
        self._by_hash: dict[str, Session] = {}

    @classmethod
    def from_config(cls, config: GoogleOAuthConfig, clock: Clock = time.time) -> "SessionManager":
        return cls(ttl_seconds=config.session_ttl_seconds,
                   idle_seconds=config.session_idle_seconds,
                   absolute_seconds=config.session_absolute_seconds,
                   clock=clock)

    def create(self, user_id: str, *, user_agent: Optional[str] = None,
               ip: Optional[str] = None) -> IssuedSession:
        if not isinstance(user_id, str) or not user_id.strip():
            raise SessionError("user_id must be a non-empty string")
        now = self._clock()
        token = "cra_" + secrets.token_urlsafe(32)
        session = Session(
            id=uuid.uuid4().hex, user_id=user_id,
            token_hash=_hash_value(token), created_at=now,
            expires_at=min(now + self._ttl, now + self._absolute),
            last_seen_at=now,
            user_agent_hash=_hash_value(user_agent) if user_agent else None,
            ip_hash=_hash_value(ip) if ip else None)
        with self._lock:
            self._prune_locked(now)
            active = sorted(
                (s for s in self._by_hash.values()
                 if s.user_id == user_id and not s.is_revoked),
                key=lambda s: s.created_at)
            # Cap concurrent sessions: revoke the oldest beyond the limit.
            for old in active[:max(0, len(active) - self._max_per_user + 1)]: old.revoked_at = now
            self._by_hash[session.token_hash] = session
        return IssuedSession(token=token, session=replace(session))

    def validate(self, token: Optional[str], *, touch: bool = True) -> Optional[Session]:
        """Return the live session for ``token`` or None; unknown/malformed/revoked/expired tokens
        are indistinguishable."""
        if not isinstance(token, str) or not _SESSION_TOKEN_RE.match(token): return None
        now = self._clock()
        with self._lock:
            session = self._by_hash.get(_hash_value(token))
            if session is None or session.is_revoked: return None
            if now >= session.expires_at or \
                    now >= session.created_at + self._absolute or \
                    now - session.last_seen_at > self._idle:
                del self._by_hash[session.token_hash]
                return None
            if touch:
                session.last_seen_at = now
                if session.expires_at - now < self._ttl / 2:
                    session.expires_at = min(now + self._ttl, session.created_at + self._absolute)
            return replace(session)

    def rotate(self, token: Optional[str]) -> Optional[IssuedSession]:
        """Replace a live session token with a fresh one (fixation guard); the absolute cap stays
        anchored to original creation."""
        current = self.validate(token, touch=False)
        if current is None: return None
        issued = self.create(current.user_id)
        now = self._clock()
        with self._lock:
            stored = self._by_hash.get(_hash_value(issued.token))
            if stored is not None:
                stored.created_at = current.created_at
                stored.expires_at = min(now + self._ttl, current.created_at + self._absolute)
                issued = IssuedSession(token=issued.token, session=replace(stored))
        self.revoke(token)
        return issued

    def revoke(self, token: Optional[str]) -> bool:
        """Revoke one session by raw token. Returns True if it existed."""
        if not isinstance(token, str) or not _SESSION_TOKEN_RE.match(token): return False
        with self._lock:
            session = self._by_hash.get(_hash_value(token))
            if session is None or session.is_revoked: return False
            session.revoked_at = self._clock()
            return True

    def revoke_all_for_user(self, user_id: str) -> int:
        now = self._clock()
        count = 0
        with self._lock:
            for session in self._by_hash.values():
                if session.user_id == user_id and not session.is_revoked:
                    session.revoked_at = now
                    count += 1
        return count

    def active_sessions(self, user_id: str) -> list[Session]:
        now = self._clock()
        with self._lock:
            return [replace(s) for s in self._by_hash.values()
                    if s.user_id == user_id and not s.is_revoked
                    and now < s.expires_at
                    and now - s.last_seen_at <= self._idle]

    def prune(self) -> int:
        with self._lock: return self._prune_locked(self._clock())

    def _prune_locked(self, now: float) -> int:
        dead = [h for h, s in self._by_hash.items()
                if now >= s.expires_at
                or now >= s.created_at + self._absolute
                or now - s.last_seen_at > self._idle]
        for token_hash in dead: del self._by_hash[token_hash]
        return len(dead)

    def __len__(self) -> int:
        with self._lock: return len(self._by_hash)

# Cookies

def build_session_cookie(config: GoogleOAuthConfig, token: str, expires_at: float, now: float) -> str:
    """Build the session ``Set-Cookie`` value: always HttpOnly + SameSite=Lax/Strict, Secure unless
    explicitly disabled for local development."""
    if not isinstance(token, str) or not _SESSION_TOKEN_RE.match(token):
        raise SessionError("refusing to put a malformed token in a cookie")
    max_age = max(0, int(expires_at - now))
    parts = [f"{config.cookie_name}={token}", f"Path={config.cookie_path}",
             f"Max-Age={max_age}", f"Expires={formatdate(expires_at, usegmt=True)}",
             "HttpOnly", f"SameSite={config.cookie_samesite}"]
    if config.cookie_secure: parts.append("Secure")
    return "; ".join(parts)

def build_clear_cookie(config: GoogleOAuthConfig) -> str:
    """Build a ``Set-Cookie`` value that deletes the session cookie."""
    parts = [f"{config.cookie_name}=", f"Path={config.cookie_path}", "Max-Age=0",
             f"Expires={formatdate(0, usegmt=True)}", "HttpOnly",
             f"SameSite={config.cookie_samesite}"]
    if config.cookie_secure: parts.append("Secure")
    return "; ".join(parts)

def parse_cookies(header: Optional[str]) -> dict[str, str]:
    """Parse a ``Cookie`` request header into a dict (first value wins)."""
    cookies: dict[str, str] = {}
    if not header or not isinstance(header, str): return cookies
    for chunk in header.split(";"):
        name, sep, value = chunk.partition("=")
        name = name.strip()
        if not sep or not name or name in cookies: continue
        value = value.strip()
        if len(value) >= 2 and value.startswith('"') and value.endswith('"'): value = value[1:-1]
        cookies[name] = value
    return cookies

def extract_session_token(config: GoogleOAuthConfig, cookie_header: Optional[str]) -> Optional[str]:
    token = parse_cookies(cookie_header).get(config.cookie_name)
    if token and _SESSION_TOKEN_RE.match(token): return token
    return None

# Token exchange transport (injectable)

class TokenTransport(Protocol):
    """Anything that can exchange an authorization code for tokens. Tests inject a fake; production
    uses UrllibTokenTransport. A plain callable with the same kwargs is also accepted."""
    def exchange_code(self, *, token_endpoint: str, code: str,
                      code_verifier: str, redirect_uri: str,
                      client_id: str, client_secret: str,
                      timeout: float) -> Mapping[str, Any]:
        ...

def _read_json_response(raw: bytes, error_type: type[AuthError]) -> dict[str, Any]:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise error_type("provider returned a non-JSON response") from None
    if not isinstance(data, dict): raise error_type("provider returned an unexpected JSON shape")
    return data

def _provider_error(data: Mapping[str, Any]) -> str:
    """Short, secret-free description of an OAuth error response."""
    error = data.get("error")
    description = data.get("error_description")
    parts = [str(p)[:200] for p in (error, description) if isinstance(p, str) and p.strip()]
    return ": ".join(parts) if parts else "unknown provider error"

class UrllibTokenTransport:
    """Production transport: POSTs the code exchange to Google over HTTPS."""
    def exchange_code(self, *, token_endpoint: str, code: str,
                      code_verifier: str, redirect_uri: str,
                      client_id: str, client_secret: str,
                      timeout: float) -> Mapping[str, Any]:
        body = urllib.parse.urlencode({
            "grant_type": "authorization_code", "code": code,
            "code_verifier": code_verifier, "redirect_uri": redirect_uri,
            "client_id": client_id, "client_secret": client_secret}).encode("ascii")
        request = urllib.request.Request(
            token_endpoint, data=body, method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded",
                     "Accept": "application/json", "User-Agent": "cra-assistant-auth/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return _read_json_response(response.read(1_048_576), TokenExchangeError)
        except urllib.error.HTTPError as exc:
            try:
                data = _read_json_response(exc.read(65_536), TokenExchangeError)
                detail = _provider_error(data)
            except AuthError:
                detail = f"HTTP {exc.code}"
            raise TokenExchangeError(f"Google rejected the code exchange ({detail})") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TokenExchangeError(
                f"could not reach Google token endpoint: {exc.__class__.__name__}"
            ) from None

# id_token verification: RS256 against Google JWKS, stdlib only

class IdTokenVerifier(Protocol):
    """Anything that verifies an id_token and returns its claims."""
    def verify(self, id_token: str, *, nonce: Optional[str]) -> Mapping[str, Any]:
        ...

# DER prefix of the SHA-256 DigestInfo structure (RFC 8017).
_SHA256_DIGEST_INFO_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")

def _default_jwks_fetcher(uri: str, timeout: float) -> Mapping[str, Any]:
    request = urllib.request.Request(
        uri, headers={"Accept": "application/json", "User-Agent": "cra-assistant-auth/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return _read_json_response(response.read(1_048_576), IdTokenError)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise IdTokenError(f"could not fetch Google signing keys: {exc.__class__.__name__}") from None

class GoogleIdTokenVerifier:
    """Verify Google id_tokens: RS256 signature + full claim validation. Keys come from Google's
    JWKS via an injectable fetcher and are cached (unknown kid triggers one refresh). RSA
    verification uses pow() with strict PKCS#1 v1.5 comparison; non-RS256 alg values are
    rejected before any key use."""
    def __init__(self, config: GoogleOAuthConfig, *,
                 jwks_fetcher: Optional[Callable[[str, float], Mapping[str, Any]]] = None,
                 clock: Clock = time.time,
                 cache_ttl_seconds: int = 3600) -> None:
        self._config, self._clock = config, clock
        self._fetch = jwks_fetcher or _default_jwks_fetcher
        self._cache_ttl = cache_ttl_seconds
        self._lock = threading.Lock()
        self._keys: dict[str, tuple[int, int]] = {}
        self._fetched_at: float = 0.0

    def verify(self, id_token: str, *, nonce: Optional[str]) -> Mapping[str, Any]:
        if not isinstance(id_token, str) or len(id_token) > 16_384:
            raise IdTokenError("id_token is missing or implausibly large")
        segments = id_token.split(".")
        if len(segments) != 3: raise IdTokenError("id_token is not a three-part JWT")
        header = self._decode_json_segment(segments[0], "header")
        claims = self._decode_json_segment(segments[1], "payload")
        if header.get("alg") != "RS256": raise IdTokenError(f"refusing id_token alg {header.get('alg')!r}")
        if header.get("typ") not in (None, "JWT"): raise IdTokenError("id_token typ is not JWT")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid: raise IdTokenError("id_token header has no kid")
        signature = _b64url_decode(segments[2])
        modulus, exponent = self._key_for(kid)
        self._verify_rs256(f"{segments[0]}.{segments[1]}".encode("ascii"), signature, modulus, exponent)
        return validate_id_token_claims(claims, self._config, nonce=nonce, now=self._clock())

    @staticmethod
    def _decode_json_segment(segment: str, what: str) -> dict[str, Any]:
        try:
            data = json.loads(_b64url_decode(segment).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise IdTokenError(f"id_token {what} is not valid JSON") from None
        if not isinstance(data, dict): raise IdTokenError(f"id_token {what} is not a JSON object")
        return data

    @staticmethod
    def _verify_rs256(signing_input: bytes, signature: bytes, modulus: int, exponent: int) -> None:
        key_size = (modulus.bit_length() + 7) // 8
        if len(signature) != key_size: raise IdTokenError("id_token signature has the wrong length")
        signature_int = int.from_bytes(signature, "big")
        if signature_int >= modulus: raise IdTokenError("id_token signature is out of range")
        encoded = pow(signature_int, exponent, modulus).to_bytes(key_size, "big")
        digest_info = _SHA256_DIGEST_INFO_PREFIX + hashlib.sha256(signing_input).digest()
        padding = b"\xff" * (key_size - len(digest_info) - 3)
        expected = b"\x00\x01" + padding + b"\x00" + digest_info
        if len(padding) < 8 or not hmac.compare_digest(encoded, expected):
            raise IdTokenError("id_token signature verification failed")

    def _key_for(self, kid: str) -> tuple[int, int]:
        now = self._clock()
        with self._lock:
            fresh = now - self._fetched_at < self._cache_ttl
            if fresh and kid in self._keys: return self._keys[kid]
            self._refresh_locked(now)
            key = self._keys.get(kid)
            if key is None: raise IdTokenError("id_token signing key is not published by Google")
            return key

    def _refresh_locked(self, now: float) -> None:
        try:
            document = self._fetch(self._config.jwks_uri, self._config.http_timeout_seconds)
        except IdTokenError:
            raise
        except Exception as exc:  # injected fetcher failure
            raise IdTokenError(f"could not fetch Google signing keys: {exc.__class__.__name__}") from None
        keys: dict[str, tuple[int, int]] = {}
        entries = document.get("keys") if isinstance(document, Mapping) else None
        if not isinstance(entries, list): raise IdTokenError("Google JWKS document has no keys list")
        for entry in entries:
            parsed = self._parse_jwk(entry)
            if parsed is not None: keys[parsed[0]] = parsed[1]
        if not keys: raise IdTokenError("Google JWKS document contains no usable RSA keys")
        self._keys = keys
        self._fetched_at = now

    @staticmethod
    def _parse_jwk(entry: Any) -> Optional[tuple[str, tuple[int, int]]]:
        if not isinstance(entry, Mapping): return None
        if entry.get("kty") != "RSA": return None
        if entry.get("use") not in (None, "sig"): return None
        if entry.get("alg") not in (None, "RS256"): return None
        kid, n_text, e_text = entry.get("kid"), entry.get("n"), entry.get("e")
        if not all(isinstance(v, str) and v for v in (kid, n_text, e_text)): return None
        try:
            modulus = int.from_bytes(_b64url_decode(n_text), "big")  # type: ignore[arg-type]
            exponent = int.from_bytes(_b64url_decode(e_text), "big")  # type: ignore[arg-type]
        except IdTokenError:
            return None
        if modulus.bit_length() < 2048 or exponent < 3 or exponent % 2 == 0: return None
        return kid, (modulus, exponent)  # type: ignore[return-value]

# The sign-in service

@dataclass(frozen=True)
class AuthorizationRequest:
    """Where to send the browser to start Google sign-in."""
    url: str
    state: str = field(repr=False)
    expires_at: float
    redirect_after: str

    def __str__(self) -> str:
        return self.url

@dataclass(frozen=True)
class AuthResult:
    """Outcome of a successful callback: user + fresh session + cookie."""
    user: User
    session_token: str = field(repr=False)
    session: Session
    cookie_header: str = field(repr=False)
    redirect_after: str
    is_new_user: bool

    def to_public_dict(self) -> dict[str, Any]:
        """Safe-to-serialize view; never contains the session token."""
        return {"user": self.user.to_public_dict(), "redirect_after": self.redirect_after,
                "is_new_user": self.is_new_user, "session_expires_at": self.session.expires_at}

class GoogleAuthService:
    """Google-only sign-in: authorization URL, callback, sessions, logout. Transport/verifier/clock
    are injectable (defaults talk to Google over HTTPS); pass client_key (client IP) for
    per-client rate limiting."""
    def __init__(self, config: GoogleOAuthConfig, *,
                 user_store: Optional[InMemoryUserStore] = None,
                 session_manager: Optional[SessionManager] = None,
                 transport: Optional[Any] = None,
                 id_token_verifier: Optional[Any] = None,
                 state_store: Optional[StateStore] = None,
                 clock: Clock = time.time,
                 start_rate_limiter: Optional[RateLimiter] = None,
                 callback_rate_limiter: Optional[RateLimiter] = None) -> None:
        self.config = config
        self._clock = clock
        self.users = user_store or InMemoryUserStore()
        self.sessions = session_manager or SessionManager.from_config(config, clock)
        self._transport = transport or UrllibTokenTransport()
        self._verifier = id_token_verifier or GoogleIdTokenVerifier(config, clock=clock)
        self._states = state_store or StateStore(config.state_ttl_seconds, clock)
        self._start_limiter = start_rate_limiter or RateLimiter(
            max_attempts=30, window_seconds=600, clock=clock)
        self._callback_limiter = callback_rate_limiter or RateLimiter(
            max_attempts=10, window_seconds=600, clock=clock)


    def build_authorization_url(self, redirect_after: str = "/",
                                client_key: Optional[str] = None) -> AuthorizationRequest:
        """Create state+PKCE material and return the Google consent URL."""
        if client_key is not None:
            self._start_limiter.check(client_key)
            self._start_limiter.record(client_key)
        state, pending = self._states.create(redirect_after)
        params = {"client_id": self.config.client_id, "redirect_uri": self.config.redirect_uri,
                  "response_type": "code", "scope": " ".join(self.config.scopes),
                  "state": state, "nonce": pending.nonce,
                  "code_challenge": code_challenge_for(pending.code_verifier),
                  "code_challenge_method": "S256", "access_type": "online",
                  "prompt": "select_account", "include_granted_scopes": "false"}
        if len(self.config.allowed_hosted_domains) == 1:
            params["hd"] = self.config.allowed_hosted_domains[0]
        url = self.config.authorization_endpoint + "?" + urllib.parse.urlencode(params)
        return AuthorizationRequest(url=url, state=state,
                                    expires_at=pending.expires_at,
                                    redirect_after=pending.redirect_after)


    def handle_callback_params(self, params: Mapping[str, Any],
                               client_key: Optional[str] = None,
                               **kwargs: Any) -> AuthResult:
        """Handle the raw query parameters Google redirects back with."""
        error = params.get("error")
        if error:
            if client_key is not None: self._callback_limiter.record(client_key)
            description = params.get("error_description")
            detail = f": {str(description)[:200]}" if description else ""
            raise OAuthError(f"Google sign-in was not completed ({error}{detail})")
        code = params.get("code")
        state = params.get("state")
        return self.handle_callback(
            code if isinstance(code, str) else "",
            state if isinstance(state, str) else "",
            client_key=client_key, **kwargs)

    def handle_callback(self, code: str, state: str,
                        client_key: Optional[str] = None, *,
                        user_agent: Optional[str] = None,
                        ip: Optional[str] = None) -> AuthResult:
        """Validate the callback, exchange the code, open a session. State is consumed before the
        exchange, so a callback URL can never be replayed."""
        if client_key is not None: self._callback_limiter.check(client_key)
        try:
            return self._handle_callback(code, state, user_agent=user_agent, ip=ip)
        except AuthError:
            if client_key is not None: self._callback_limiter.record(client_key)
            raise
        else:
            if client_key is not None: self._callback_limiter.reset(client_key)

    def _handle_callback(self, code: str, state: str, *,
                         user_agent: Optional[str],
                         ip: Optional[str]) -> AuthResult:
        if not isinstance(code, str) or not code.strip() or len(code) > 2048:
            raise OAuthError("missing or malformed authorization code")
        pending = self._states.consume(state)
        token_response = self._exchange_code(code.strip(), pending.code_verifier)
        if token_response.get("error"):
            raise TokenExchangeError(f"Google rejected the code exchange ({_provider_error(token_response)})")
        id_token = token_response.get("id_token")
        if not isinstance(id_token, str) or not id_token:
            raise IdTokenError("Google token response contains no id_token")
        claims = self._verify_id_token(id_token, pending.nonce)
        # Re-validate even though the verifier checked: an injected or
        # buggy verifier must not be able to smuggle bad claims through.
        claims = validate_id_token_claims(claims, self.config, nonce=pending.nonce, now=self._clock())
        user, created = self.users.upsert_from_claims(claims, self._clock())
        issued = self.sessions.create(user.id, user_agent=user_agent, ip=ip)
        cookie = build_session_cookie(self.config, issued.token, issued.session.expires_at, self._clock())
        logger.info("google sign-in ok user=%s new=%s", user.id, created)
        return AuthResult(user=user, session_token=issued.token, session=issued.session,
                          cookie_header=cookie, redirect_after=pending.redirect_after,
                          is_new_user=created)

    def _exchange_code(self, code: str, code_verifier: str) -> Mapping[str, Any]:
        kwargs = {"token_endpoint": self.config.token_endpoint, "code": code,
                  "code_verifier": code_verifier, "redirect_uri": self.config.redirect_uri,
                  "client_id": self.config.client_id,
                  "client_secret": self.config.client_secret,
                  "timeout": self.config.http_timeout_seconds}
        try:
            exchange = getattr(self._transport, "exchange_code", None)
            result = exchange(**kwargs) if exchange is not None else self._transport(**kwargs)
        except AuthError:
            raise
        except Exception as exc:
            raise TokenExchangeError(f"code exchange failed: {exc.__class__.__name__}") from None
        if not isinstance(result, Mapping):
            raise TokenExchangeError("token endpoint returned an unexpected shape")
        return result

    def _verify_id_token(self, id_token: str, nonce: str) -> Mapping[str, Any]:
        try:
            verify = getattr(self._verifier, "verify", None)
            claims = verify(id_token, nonce=nonce) if verify is not None \
                else self._verifier(id_token, nonce=nonce)
        except AuthError:
            raise
        except Exception as exc:
            raise IdTokenError(f"id_token verification failed: {exc.__class__.__name__}") from None
        if not isinstance(claims, Mapping):
            raise IdTokenError("id_token verifier returned an unexpected shape")
        return claims


    def current_user(self, session_token: Optional[str]) -> Optional[User]:
        """Resolve a session token to its user, renewing the session."""
        session = self.sessions.validate(session_token)
        if session is None: return None
        return self.users.get_by_id(session.user_id)

    def current_user_from_cookie(self, cookie_header: Optional[str]) -> Optional[User]:
        return self.current_user(extract_session_token(self.config, cookie_header))

    def require_user(self, session_token: Optional[str]) -> User:
        user = self.current_user(session_token)
        if user is None: raise SessionError("a valid session is required")
        return user

    def logout(self, session_token: Optional[str]) -> str:
        """Revoke the session; returns the cookie header that clears it."""
        self.sessions.revoke(session_token)
        return build_clear_cookie(self.config)

    def logout_everywhere(self, user_id: str) -> int:
        return self.sessions.revoke_all_for_user(user_id)


    def login_with_password(self, email: str, password: str) -> AuthResult:
        raise PasswordAuthDisabledError("password sign-in does not exist here; use Google sign-in")

    def register_with_password(self, email: str, password: str) -> User:
        raise PasswordAuthDisabledError("password registration does not exist here; use Google sign-in")

def login_with_password(email: str, password: str) -> AuthResult:
    """Always refused: this system is Google-only, with no passwords."""
    raise PasswordAuthDisabledError("password sign-in does not exist here; use Google sign-in")

def register_with_password(email: str, password: str) -> User:
    """Always refused: this system is Google-only, with no passwords."""
    raise PasswordAuthDisabledError("password registration does not exist here; use Google sign-in")
