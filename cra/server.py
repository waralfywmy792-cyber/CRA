"""HTTP JSON API for the CRA assistant (Python 3.11+, stdlib only).
Depends only on cra.storage.Database. Google sign-in is delegated to an
injectable auth handler: explicit None -> routes answer 501; AUTO (default)
lazily uses cra.auth (create_auth_handler/AuthHandler/GoogleAuthService via
GoogleOAuthConfig.from_env) and answers 501 auth_not_configured if absent or
unconfigured; tests inject a fake. Handler interface: start_google_login(ctx)
-> str|{"redirect_url": str}; handle_google_callback(ctx) -> {"user":
{google_sub,email,display_name?,avatar_url?}} | {"user_id": str} |
{"session_token": str}; optional logout(ctx)/current_user(ctx). On callback
this server upserts the user, creates the DB session and sets an HttpOnly
cookie (Authorization: Bearer is also accepted)."""
from __future__ import annotations
import json, logging, os, re, threading, time, uuid
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional, Sequence
from urllib.parse import parse_qs, quote, unquote, urlparse
try:  # package import (normal) with a fallback for direct module execution
    from .storage import (ConflictError, Database, NotFoundError, StorageError, ValidationError,)
except ImportError:  # pragma: no cover - exercised only when run as a script
    from storage import (  # type: ignore[no-redef]
        ConflictError,
        Database,
        NotFoundError,
        StorageError,
        ValidationError,
    )
__all__ = ["AUTO", "ApiError", "RateLimiter", "RequestContext", "ServerConfig", "create_server", "run",]
logger = logging.getLogger("cra.server")
# Sentinel: discover cra.auth at request time if it exists.
AUTO = object()
_VERSION = "0.1.0"
_ID = r"(?P<id>[A-Za-z0-9_-]{1,128})"
_MID = r"(?P<message_id>[A-Za-z0-9_-]{1,128})"

class ApiError(Exception):
    """An error that maps directly onto the unified JSON error envelope."""
    def __init__(self, status: int, code: str, message: str, *, details: Optional[dict] = None, headers: Optional[dict] = None,) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers or {}
def _bad_request(message: str) -> ApiError:
    return ApiError(400, "bad_request", message)
def _unauthorized(message: str = "authentication required") -> ApiError:
    return ApiError(401, "unauthorized", message)
def _not_found(resource: str = "resource") -> ApiError:
    return ApiError(404, "not_found", f"{resource} not found")
@dataclass
class RequestContext:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: Any  # email.message.Message-like, case-insensitive .get()
    body: bytes
    json: Optional[dict]
    client_ip: str
    cookies: dict[str, str]
    request_id: str
    path_params: dict[str, str] = field(default_factory=dict)
    user: Optional[dict] = None
    session: Optional[dict] = None
    session_token: Optional[str] = None
    def query_one(self, name: str, default: Optional[str] = None) -> Optional[str]:
        values = self.query.get(name)
        return values[0] if values else default
    def require_json(self) -> dict:
        if self.json is None:
            raise _bad_request("a JSON object body is required")
        return self.json
@dataclass
class ServerConfig:
    database: Database
    host: str = "127.0.0.1"
    port: int = 8000
    auth_handler: Any = AUTO
    max_body_bytes: int = 1_048_576
    rate_limit_requests: int = 120
    rate_limit_window_seconds: float = 60.0
    session_cookie_name: str = "cra_session"
    session_ttl_seconds: int = 7 * 24 * 3600
    secure_cookie: bool = False
    enable_hsts: bool = False
    allowed_origins: tuple[str, ...] = ()
    post_login_redirect: Optional[str] = None
    trust_proxy_headers: bool = False
class RateLimiter:
    """Sliding-window limiter keyed by client identity (thread-safe)."""
    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = max(1, int(limit))
        self.window = max(0.1, float(window_seconds))
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
    def check(self, key: str) -> tuple[bool, int, float]:
        """Return ``(allowed, remaining, retry_after_seconds)``."""
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                retry = max(0.0, bucket[0] + self.window - now)
                return False, 0, retry
            bucket.append(now)
            return True, self.limit - len(bucket), 0.0
    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
@dataclass
class _Response:
    status: int = 200
    payload: Optional[dict] = None
    headers: dict[str, str] = field(default_factory=dict)
    raw_body: Optional[bytes] = None
    content_type: str = "application/json; charset=utf-8"
def _json_response(status: int, payload: dict, headers: Optional[dict] = None) -> _Response:
    return _Response(status=status, payload=payload, headers=headers or {})
class _GoogleAuthAdapter:
    """Adapt cra.auth.GoogleAuthService to the handler interface above.
    The service verifies Google identity; this server then upserts the user
    into SQLite and issues its own DB-backed session, so there is exactly
    one session store. Construction reads config via
    ``GoogleOAuthConfig.from_env()`` and raises if unconfigured (-> 501).
    """
    def __init__(self, auth_module: Any) -> None:
        config = auth_module.GoogleOAuthConfig.from_env()
        self._service = auth_module.GoogleAuthService(config)
    def start_google_login(self, ctx: RequestContext) -> dict:
        result = self._service.build_authorization_url(redirect_after=ctx.query_one("next") or "/", client_key=ctx.client_ip)
        return {"redirect_url": getattr(result, "url", str(result))}
    def handle_google_callback(self, ctx: RequestContext) -> dict:
        params = {key: values[0] for key, values in ctx.query.items() if values}
        result = self._service.handle_callback_params(
            params, client_key=ctx.client_ip,
            user_agent=(ctx.headers.get("User-Agent", "") if ctx.headers else ""),
            ip=ctx.client_ip)
        user = result.user
        return {"user": {"google_sub": user.google_sub, "email": user.email,
                         "display_name": user.name or "",
                         "avatar_url": user.picture or ""}}
    def logout(self, ctx: RequestContext) -> None:
        if ctx.session_token:
            self._service.logout(ctx.session_token)
class Application:
    """Routing + endpoint logic, independent of the socket layer."""
    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.db = config.database
        self.started_at = time.monotonic()
        self.rate_limiter = RateLimiter(config.rate_limit_requests, config.rate_limit_window_seconds)
        self._auth_cache: Any = AUTO  # resolved lazily, then cached
        self._routes: list[tuple[str, re.Pattern, Callable]] = []
        self._register_routes()
    def _add(self, method: str, pattern: str, handler: Callable) -> None:
        self._routes.append((method, re.compile(f"^{pattern}$"), handler))
    def _register_routes(self) -> None:
        add = self._add
        add("GET", r"/health", self.health)
        add("GET", r"/ready", self.ready)
        add("GET", r"/api/health", self.health)
        add("GET", r"/api/ready", self.ready)
        add("GET", r"/auth/google/start", self.google_start)
        add("GET", r"/auth/google/callback", self.google_callback)
        add("POST", r"/auth/logout", self.logout)
        add("GET", r"/auth/me", self.me)
        add("GET", r"/api/conversations", self.list_conversations)
        add("POST", r"/api/conversations", self.create_conversation)
        add("GET", rf"/api/conversations/{_ID}", self.get_conversation)
        add("PATCH", rf"/api/conversations/{_ID}", self.update_conversation)
        add("DELETE", rf"/api/conversations/{_ID}", self.delete_conversation)
        add("GET", rf"/api/conversations/{_ID}/messages", self.list_messages)
        add("POST", rf"/api/conversations/{_ID}/messages", self.create_message)
        add("GET", rf"/api/conversations/{_ID}/messages/{_MID}", self.get_message)
        add("PATCH", rf"/api/conversations/{_ID}/messages/{_MID}", self.update_message)
        add("DELETE", rf"/api/conversations/{_ID}/messages/{_MID}", self.delete_message)
        add("GET", r"/api/memories", self.list_memories)
        add("POST", r"/api/memories", self.upsert_memory)
        add("DELETE", r"/api/memories/(?P<key>[^/]{1,200})", self.delete_memory)
        add("GET", r"/api/approvals", self.list_approvals)
        add("POST", rf"/api/approvals/{_ID}/decision", self.decide_approval)
        add("GET", r"/api/audit", self.list_audit)
    def dispatch(self, ctx: RequestContext) -> _Response:
        allowed_methods: list[str] = []
        for method, pattern, handler in self._routes:
            match = pattern.match(ctx.path)
            if not match:
                continue
            if method != ctx.method:
                allowed_methods.append(method)
                continue
            ctx.path_params = { key: unquote(value) for key, value in match.groupdict().items() }
            return handler(ctx)
        if allowed_methods:
            raise ApiError(
                405,
                "method_not_allowed",
                f"{ctx.method} is not allowed on {ctx.path}",
                headers={"Allow": ", ".join(sorted(set(allowed_methods)))},
            )
        raise _not_found("route")
    def _resolve_auth_handler(self) -> Any:
        configured = self.config.auth_handler
        if configured is not AUTO:
            return configured
        if self._auth_cache is not AUTO:
            return self._auth_cache
        handler: Any = None
        try:
            from . import auth as auth_module  # type: ignore[attr-defined]
        except Exception:
            try:
                import cra.auth as auth_module  # type: ignore[no-redef]
            except Exception:
                auth_module = None
        if auth_module is not None:
            factory = getattr(auth_module, "create_auth_handler", None)
            cls = getattr(auth_module, "AuthHandler", None)
            try:
                if callable(factory):
                    handler = factory(self.db)
                elif callable(cls):
                    handler = cls(self.db)
                elif hasattr(auth_module, "GoogleAuthService"):
                    handler = _GoogleAuthAdapter(auth_module)
                elif hasattr(auth_module, "google_start") or hasattr(auth_module, "start_google_login"):
                    handler = auth_module
            except Exception as exc:  # e.g. Google env vars not set yet
                logger.warning("cra.auth present but not initialised: %s", exc)
                handler = None
        self._auth_cache = handler
        return handler
    def _require_auth_handler(self) -> Any:
        handler = self._resolve_auth_handler()
        if handler is None:
            raise ApiError(501, "auth_not_configured", "Google sign-in is not configured on this server " "(cra.auth is unavailable)",)
        return handler
    @staticmethod
    def _call(handler: Any, names: Sequence[str], ctx: RequestContext) -> Any:
        for name in names:
            method = getattr(handler, name, None)
            if callable(method):
                try:
                    return method(ctx)
                except ApiError:
                    raise
                except Exception as exc:
                    if type(exc).__name__.endswith(("AuthError", "OAuthError")):
                        raise ApiError(401, "auth_failed", str(exc)[:300])
                    raise
        raise ApiError(501, "auth_not_configured", f"auth handler does not implement {' or '.join(names)}",)
    def _session_token_from(self, ctx: RequestContext) -> Optional[str]:
        header = ctx.headers.get("Authorization", "") if ctx.headers else ""
        if header.lower().startswith("bearer "):
            return header[7:].strip() or None
        return ctx.cookies.get(self.config.session_cookie_name)
    def authenticate(self, ctx: RequestContext) -> dict:
        """Populate ctx.user/session from cookie or Bearer token, or 401."""
        token = self._session_token_from(ctx)
        ctx.session_token = token
        if token:
            session = self.db.get_session_by_token(token)
            if session is not None:
                user = self.db.get_user(session["user_id"])
                if user is not None:
                    ctx.session, ctx.user = session, user
                    return user
        handler = self._resolve_auth_handler()
        if handler is not None and callable(getattr(handler, "current_user", None)):
            try:
                user = handler.current_user(ctx)
            except Exception:
                logger.exception("auth handler current_user failed")
                user = None
            if isinstance(user, dict) and user.get("id"):
                ctx.user = user
                return user
        raise _unauthorized()
    def _cookie_header(self, token: str, max_age: int) -> str:
        parts = [f"{self.config.session_cookie_name}={quote(token, safe='')}", "Path=/", f"Max-Age={max_age}", "HttpOnly", "SameSite=Lax",]
        if self.config.secure_cookie:
            parts.append("Secure")
        return "; ".join(parts)
    def _audit(self, ctx: RequestContext, action: str, **kwargs: Any) -> None:
        try:
            self.db.log_audit(action, user_id=(ctx.user or {}).get("id"), ip_address=ctx.client_ip, **kwargs,)
        except Exception:  # auditing must never break the request
            logger.exception("audit log failed for %s", action)
    def health(self, ctx: RequestContext) -> _Response:
        return _json_response(200, {"status": "ok", "version": _VERSION, "uptime_seconds": round(time.monotonic() - self.started_at, 3),},)
    def ready(self, ctx: RequestContext) -> _Response:
        if not self.db.ping():
            raise ApiError(503, "not_ready", "database is not ready")
        return _json_response(200, {"status": "ready", "schema_version": self.db.schema_version()},)
    def google_start(self, ctx: RequestContext) -> _Response:
        handler = self._require_auth_handler()
        result = self._call(handler, ("start_google_login", "google_start", "authorization_url"), ctx)
        redirect_url = result if isinstance(result, str) else None
        if isinstance(result, dict):
            redirect_url = result.get("redirect_url") or result.get("url")
        if not redirect_url or not isinstance(redirect_url, str):
            raise ApiError(502, "auth_upstream_error", "auth handler returned no redirect URL")
        wants_json = ctx.query_one("format") == "json" or "application/json" in (ctx.headers.get("Accept", "") if ctx.headers else "")
        if wants_json:
            return _json_response(200, {"redirect_url": redirect_url})
        return _Response(status=302, headers={"Location": redirect_url}, raw_body=b"")
    def google_callback(self, ctx: RequestContext) -> _Response:
        handler = self._require_auth_handler()
        result = self._call(handler, ("handle_google_callback", "google_callback", "callback"), ctx)
        if not isinstance(result, dict):
            raise ApiError(502, "auth_upstream_error", "auth handler returned an invalid callback result")
        user: Optional[dict] = None
        token: Optional[str] = result.get("session_token")
        profile = result.get("user") if isinstance(result.get("user"), dict) else None
        if profile and profile.get("google_sub") and profile.get("email"):
            user = self.db.upsert_google_user(
                google_sub=str(profile["google_sub"]),
                email=str(profile["email"]),
                display_name=str(profile.get("display_name") or ""),
                avatar_url=str(profile.get("avatar_url") or ""),
            )
        elif result.get("user_id"):
            user = self.db.get_user(str(result["user_id"]))
            if user is None:
                raise ApiError(502, "auth_upstream_error", "auth handler returned an unknown user_id")
        elif profile and profile.get("id"):
            user = self.db.get_user(str(profile["id"])) or profile
        if token:
            session = self.db.get_session_by_token(token)
            if session is None:
                raise ApiError(502, "auth_upstream_error", "auth handler returned an invalid session token")
            user = user or self.db.get_user(session["user_id"])
        elif user is not None:
            token, _session = self.db.create_session(
                user["id"],
                ttl_seconds=self.config.session_ttl_seconds,
                user_agent=(ctx.headers.get("User-Agent", "") if ctx.headers else ""),
                ip_address=ctx.client_ip,
            )
        if not token or user is None:
            raise ApiError(502, "auth_upstream_error", "auth handler returned neither a user nor a session")
        ctx.user = user
        self._audit(ctx, "auth.login", resource_type="user", resource_id=user["id"])
        headers = { "Set-Cookie": self._cookie_header(token, self.config.session_ttl_seconds) }
        accept = ctx.headers.get("Accept", "") if ctx.headers else ""
        if self.config.post_login_redirect and "text/html" in accept:
            headers["Location"] = self.config.post_login_redirect
            return _Response(status=302, headers=headers, raw_body=b"")
        return _json_response(200, {"user": _public_user(user)}, headers)
    def logout(self, ctx: RequestContext) -> _Response:
        token = self._session_token_from(ctx)
        revoked = False
        if token:
            session = self.db.get_session_by_token(token)
            if session is not None:
                ctx.user = self.db.get_user(session["user_id"])
            revoked = self.db.revoke_session(token)
        handler = self._resolve_auth_handler()
        if handler is not None and callable(getattr(handler, "logout", None)):
            try:
                handler.logout(ctx)
            except Exception:
                logger.exception("auth handler logout failed")
        if ctx.user:
            self._audit(ctx, "auth.logout", resource_type="user", resource_id=ctx.user["id"])
        headers = {"Set-Cookie": self._cookie_header("", 0)}
        return _json_response(200, {"logged_out": True, "revoked": revoked}, headers)
    def me(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        payload: dict[str, Any] = {"user": _public_user(user)}
        if ctx.session:
            payload["session"] = {
                "id": ctx.session["id"],
                "expires_at": ctx.session["expires_at"],
                "created_at": ctx.session["created_at"],
            }
        return _json_response(200, payload)
    def _pagination(self, ctx: RequestContext) -> tuple[Any, Any]:
        return ctx.query_one("limit", "50"), ctx.query_one("offset", "0")
    def list_conversations(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        limit, offset = self._pagination(ctx)
        include_archived = ctx.query_one("include_archived") in ("1", "true", "yes")
        items = self.db.list_conversations(user["id"], limit=limit, offset=offset, include_archived=include_archived,)
        return _json_response(200, {"conversations": items})
    def create_conversation(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        body = ctx.json or {}
        conversation = self.db.create_conversation(user["id"], title=body.get("title") or "")
        self._audit(ctx, "conversation.create", resource_type="conversation", resource_id=conversation["id"])
        return _json_response(201, {"conversation": conversation})
    def get_conversation(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        conversation = self.db.require_conversation(user["id"], ctx.path_params["id"])
        return _json_response(200, {"conversation": conversation})
    def update_conversation(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        body = ctx.require_json()
        conversation = self.db.update_conversation(
            user["id"],
            ctx.path_params["id"],
            title=body.get("title"),
            archived=body.get("archived"),
        )
        return _json_response(200, {"conversation": conversation})
    def delete_conversation(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        if not self.db.delete_conversation(user["id"], ctx.path_params["id"]):
            raise _not_found("conversation")
        self._audit(ctx, "conversation.delete", resource_type="conversation", resource_id=ctx.path_params["id"])
        return _Response(status=204, raw_body=b"")
    def list_messages(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        limit, offset = self._pagination(ctx)
        if ctx.query_one("limit") is None:
            limit = "100"
        items = self.db.list_messages(user["id"], ctx.path_params["id"], limit=limit, offset=offset)
        return _json_response(200, {"messages": items})
    def create_message(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        body = ctx.require_json()
        message = self.db.create_message(
            user["id"],
            ctx.path_params["id"],
            role=str(body.get("role") or "user"),
            content=body.get("content"),
            metadata=body.get("metadata"),
        )
        return _json_response(201, {"message": message})
    def get_message(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        message = self.db.get_message(user["id"], ctx.path_params["id"], ctx.path_params["message_id"])
        if message is None:
            raise _not_found("message")
        return _json_response(200, {"message": message})
    def update_message(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        body = ctx.require_json()
        message = self.db.update_message(
            user["id"],
            ctx.path_params["id"],
            ctx.path_params["message_id"],
            content=body.get("content"),
            metadata=body.get("metadata"),
        )
        return _json_response(200, {"message": message})
    def delete_message(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        if not self.db.delete_message(user["id"], ctx.path_params["id"], ctx.path_params["message_id"]):
            raise _not_found("message")
        return _Response(status=204, raw_body=b"")
    def list_memories(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        limit, offset = self._pagination(ctx)
        return _json_response(200, {"memories": self.db.list_memories(user["id"], limit=limit, offset=offset)},)
    def upsert_memory(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        body = ctx.require_json()
        memory = self.db.upsert_memory(user["id"], key=body.get("key"), value=body.get("value"), kind=body.get("kind") or "fact",)
        return _json_response(201, {"memory": memory})
    def delete_memory(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        if not self.db.delete_memory(user["id"], ctx.path_params["key"]):
            raise _not_found("memory")
        return _Response(status=204, raw_body=b"")
    def list_approvals(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        limit, offset = self._pagination(ctx)
        return _json_response(
            200,
            {
                "approvals": self.db.list_approvals(
                    user["id"], status=ctx.query_one("status"),
                    limit=limit, offset=offset,
                )
            },
        )
    def decide_approval(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        body = ctx.require_json()
        approval = self.db.decide_approval(user["id"], ctx.path_params["id"], str(body.get("decision") or ""))
        self._audit(ctx, "approval.decide", resource_type="approval", resource_id=approval["id"], details={"decision": approval["status"]})
        return _json_response(200, {"approval": approval})
    def list_audit(self, ctx: RequestContext) -> _Response:
        user = self.authenticate(ctx)
        limit, offset = self._pagination(ctx)
        return _json_response(200, {"audit": self.db.list_audit(user["id"], limit=limit, offset=offset)},)
def _public_user(user: dict) -> dict:
    return {key: user.get(key) for key in ("id", "email", "display_name", "avatar_url", "created_at", "last_login_at")}
def _error_payload(error: ApiError, request_id: str) -> dict:
    body: dict[str, Any] = { "code": error.code, "message": error.message, "request_id": request_id, }
    if error.details:
        body["details"] = error.details
    return {"error": body}
def _storage_error_to_api(exc: StorageError) -> ApiError:
    if isinstance(exc, ValidationError):
        return ApiError(400, exc.code, str(exc))
    if isinstance(exc, NotFoundError):
        return ApiError(404, exc.code, str(exc))
    if isinstance(exc, ConflictError):
        return ApiError(409, exc.code, str(exc))
    return ApiError(500, exc.code, "storage error")
class _Handler(BaseHTTPRequestHandler):
    server_version = f"CRA/{_VERSION}"
    protocol_version = "HTTP/1.1"
    def do_GET(self) -> None:
        self._handle()
    def do_POST(self) -> None:
        self._handle()
    def do_PATCH(self) -> None:
        self._handle()
    def do_PUT(self) -> None:
        self._handle()
    def do_DELETE(self) -> None:
        self._handle()
    def do_OPTIONS(self) -> None:
        self._handle()
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.client_address[0], format % args)
    @property
    def _app(self) -> Application:
        return self.server.app  # type: ignore[attr-defined]
    @property
    def _config(self) -> ServerConfig:
        return self._app.config
    def _client_ip(self) -> str:
        if self._config.trust_proxy_headers:
            forwarded = self.headers.get("X-Forwarded-For", "")
            if forwarded:
                return forwarded.split(",")[0].strip()
        return self.client_address[0]
    def _read_body(self) -> bytes:
        transfer = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in transfer:
            raise ApiError(411, "length_required", "chunked request bodies are not supported")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            if self.command in ("POST", "PATCH", "PUT"):
                return b""
            return b""
        try:
            length = int(raw_length)
        except ValueError:
            raise _bad_request("invalid Content-Length header")
        if length < 0:
            raise _bad_request("invalid Content-Length header")
        if length > self._config.max_body_bytes:
            # Drain nothing: close the connection so unread bytes cannot be
            # mistaken for the next request on a keep-alive connection.
            self.close_connection = True
            raise ApiError(413, "payload_too_large", f"request body exceeds {self._config.max_body_bytes} bytes",)
        return self.rfile.read(length) if length else b""
    def _parse_json(self, body: bytes) -> Optional[dict]:
        if not body:
            return None
        content_type = (self.headers.get("Content-Type") or "").lower()
        if content_type and "application/json" not in content_type:
            raise ApiError(415, "unsupported_media_type", "request body must be application/json")
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise _bad_request("request body is not valid JSON")
        if not isinstance(parsed, dict):
            raise _bad_request("request body must be a JSON object")
        return parsed
    def _security_headers(self) -> dict[str, str]:
        headers = {
            "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            "Cross-Origin-Opener-Policy": "same-origin",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Cache-Control": "no-store",
        }
        if self._config.enable_hsts:
            headers["Strict-Transport-Security"] = ("max-age=31536000; includeSubDomains")
        origin = self.headers.get("Origin")
        if origin and origin in self._config.allowed_origins:
            headers["Access-Control-Allow-Origin"] = origin
            headers["Access-Control-Allow-Credentials"] = "true"
            headers["Vary"] = "Origin"
        return headers
    def _send(self, response: _Response, request_id: str, extra: Optional[dict] = None) -> None:
        if response.raw_body is not None:
            body = response.raw_body
        elif response.payload is not None:
            body = json.dumps(response.payload, ensure_ascii=False).encode("utf-8")
        else:
            body = b""
        self.send_response(response.status)
        headers = {**self._security_headers(), **response.headers, **(extra or {})}
        headers["X-Request-Id"] = request_id
        if body or response.status not in (204, 304):
            headers.setdefault("Content-Type", response.content_type)
        headers["Content-Length"] = str(len(body))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)
    def _handle(self) -> None:
        request_id = uuid.uuid4().hex
        rate_headers: dict[str, str] = {}
        try:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            if self.command == "OPTIONS":
                self._handle_preflight(request_id)
                return
            if path not in ("/health", "/ready", "/api/health", "/api/ready"):
                allowed, remaining, retry = self._app.rate_limiter.check(self._client_ip())
                rate_headers = {"X-RateLimit-Limit": str(self._app.rate_limiter.limit), "X-RateLimit-Remaining": str(remaining),}
                if not allowed:
                    raise ApiError(
                        429,
                        "rate_limited",
                        "too many requests, slow down",
                        headers={
                            **rate_headers,
                            "Retry-After": str(max(1, int(retry + 0.999))),
                        },
                    )
            body = self._read_body()
            cookies: dict[str, str] = {}
            raw_cookie = self.headers.get("Cookie")
            if raw_cookie:
                jar = SimpleCookie()
                try:
                    jar.load(raw_cookie)
                    cookies = {key: morsel.value for key, morsel in jar.items()}
                except Exception:
                    cookies = {}
            ctx = RequestContext(
                method=self.command,
                path=path,
                query=parse_qs(parsed.query, keep_blank_values=True),
                headers=self.headers,
                body=body,
                json=self._parse_json(body),
                client_ip=self._client_ip(),
                cookies=cookies,
                request_id=request_id,
            )
            response = self._app.dispatch(ctx)
            self._send(response, request_id, rate_headers)
        except ApiError as exc:
            self._send(
                _Response(status=exc.status,
                        payload=_error_payload(exc, request_id),
                        headers=exc.headers),
                request_id,
                rate_headers,
            )
        except StorageError as exc:
            error = _storage_error_to_api(exc)
            self._send(_Response(status=error.status, payload=_error_payload(error, request_id)), request_id, rate_headers,)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            logger.exception("unhandled error handling %s %s", self.command, self.path)
            error = ApiError(500, "internal_error", "internal server error")
            try:
                self._send(_Response(status=500, payload=_error_payload(error, request_id)), request_id, rate_headers,)
            except Exception:
                self.close_connection = True
    def _handle_preflight(self, request_id: str) -> None:
        origin = self.headers.get("Origin")
        if not origin or origin not in self._config.allowed_origins:
            raise ApiError(403, "origin_not_allowed", "origin is not allowed")
        headers = {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Credentials": "true",
            "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
            "Access-Control-Max-Age": "600",
            "Vary": "Origin",
        }
        self._send(_Response(status=204, raw_body=b"", headers=headers), request_id)
class CraHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    def __init__(self, config: ServerConfig) -> None:
        self.app = Application(config)
        super().__init__((config.host, config.port), _Handler)
    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"
def create_server(config: ServerConfig) -> CraHTTPServer:
    """Create (but do not start) a server; ``config.port=0`` picks a free port."""
    return CraHTTPServer(config)
def run() -> None:  # pragma: no cover - manual entry point
    logging.basicConfig(level=logging.INFO)
    database = Database(os.environ.get("CRA_DB_PATH", "cra.db"))
    config = ServerConfig(
        database=database,
        host=os.environ.get("CRA_HOST", "127.0.0.1"),
        port=int(os.environ.get("CRA_PORT", "8000")),
        secure_cookie=os.environ.get("CRA_SECURE_COOKIE") == "1",
        enable_hsts=os.environ.get("CRA_ENABLE_HSTS") == "1",
        post_login_redirect=os.environ.get("CRA_POST_LOGIN_REDIRECT") or None,
    )
    server = create_server(config)
    logger.info("CRA assistant listening on %s", server.base_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        database.close()
if __name__ == "__main__":  # pragma: no cover
    run()
