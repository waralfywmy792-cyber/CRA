"""Offline tests for cra.auth: transport/verifier are fakes; the real RS256
test uses a locally generated RSA key behind a fake JWKS fetcher."""

import base64, hashlib, io, json, sys, unittest
import urllib.error, urllib.parse, urllib.request
from unittest import mock
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cra.auth import (  # noqa: E402
    AccountConflictError, AuthError, ConfigError, GoogleAuthService,
    GoogleIdTokenVerifier, GoogleOAuthConfig, IdTokenError,
    InMemoryUserStore, OAuthError, PasswordAuthDisabledError, RateLimitError,
    RateLimiter, SessionError, SessionManager, StateError, StateStore,
    TokenExchangeError, UrllibTokenTransport, User, build_clear_cookie, build_session_cookie,
    code_challenge_for, extract_session_token, generate_code_verifier,
    login_with_password, parse_cookies, register_with_password,
    validate_id_token_claims, validate_redirect_after,
)

CLIENT_ID = "test-client.apps.googleusercontent.com"
REDIRECT = "https://app.example.com/auth/google/callback"
NOW = 1_800_000_000.0

class FakeClock:
    def __init__(self, now=NOW): self.now = now
    def __call__(self): return self.now
    def advance(self, seconds): self.now += seconds

class FakeTransport:
    """Records exchange calls; returns a queued response or raises."""

    def __init__(self, response=None, error=None):
        self.response = response if response is not None else {"id_token": "fake.jwt.token"}
        self.error, self.calls = error, []

    def exchange_code(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None: raise self.error
        return dict(self.response)

class FakeVerifier:
    def __init__(self, claims=None, error=None):
        self.claims, self.error, self.calls = claims, error, []

    def verify(self, id_token, *, nonce):
        self.calls.append((id_token, nonce))
        if self.error is not None: raise self.error
        return dict(self.claims)

def make_config(**overrides):
    values = {"client_id": CLIENT_ID, "client_secret": "test-secret", "redirect_uri": REDIRECT}
    values.update(overrides)
    return GoogleOAuthConfig(**values)

def valid_claims(clock, nonce="nonce-1", **overrides):
    claims = {
        "iss": "https://accounts.google.com", "aud": CLIENT_ID,
        "sub": "google-sub-123", "email": "User@Example.com",
        "email_verified": True, "name": "Test User",
        "picture": "https://lh3.googleusercontent.com/photo.jpg",
        "iat": clock.now - 10, "exp": clock.now + 3600, "nonce": nonce,
    }
    claims.update(overrides)
    return claims

def make_service(clock=None, config=None, transport=None, verifier=None, **kw):
    clock = clock or FakeClock()
    service = GoogleAuthService(
        config or make_config(), transport=transport or FakeTransport(),
        id_token_verifier=verifier or FakeVerifier(), clock=clock, **kw)
    return service, clock

def start(service, redirect_after="/dashboard", client_key=None):
    """Begin a flow; return (request, parsed query params)."""
    request = service.build_authorization_url(redirect_after, client_key=client_key)
    params = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(request.url).query))
    return request, params

def login(service, clock, claims_overrides=None, client_key=None, **cb_kwargs):
    """Run a full successful flow unless claims_overrides break it."""
    request, params = start(service, client_key=client_key)
    claims = valid_claims(clock, nonce=params["nonce"], **(claims_overrides or {}))
    service._verifier.claims = claims
    return service.handle_callback("auth-code", params["state"], client_key=client_key, **cb_kwargs)

class ConfigTests(unittest.TestCase):
    def test_from_env_happy_path_and_options(self):
        env = {"GOOGLE_CLIENT_ID": CLIENT_ID, "GOOGLE_CLIENT_SECRET": "s3cret",
               "GOOGLE_REDIRECT_URI": REDIRECT,
               "GOOGLE_OAUTH_SCOPES": "openid,email",
               "CRA_ALLOWED_HOSTED_DOMAINS": "Example.com, other.org",
               "CRA_ALLOWED_EMAILS": "Boss@Example.com",
               "CRA_SESSION_TTL_SECONDS": "3600", "CRA_COOKIE_SECURE": "false"}
        config = GoogleOAuthConfig.from_env(env)
        self.assertEqual(config.scopes, ("openid", "email"))
        self.assertEqual(config.allowed_hosted_domains, ("example.com", "other.org"))
        self.assertEqual(config.allowed_emails, ("boss@example.com",))
        self.assertEqual(config.session_ttl_seconds, 3600)
        self.assertFalse(config.cookie_secure)
        self.assertNotIn("s3cret", repr(config))  # secret never in repr/logs

    def test_from_env_missing_and_malformed(self):
        with self.assertRaises(ConfigError): GoogleOAuthConfig.from_env({})
        base = {"GOOGLE_CLIENT_ID": CLIENT_ID, "GOOGLE_CLIENT_SECRET": "x", "GOOGLE_REDIRECT_URI": REDIRECT}
        for bad in ({"CRA_SESSION_TTL_SECONDS": "soon"}, {"CRA_COOKIE_SECURE": "maybe"}):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                GoogleOAuthConfig.from_env({**base, **bad})

    def test_invalid_configs_rejected(self):
        cases = [
            {"client_id": " "}, {"client_secret": ""},
            {"redirect_uri": "http://app.example.com/cb"},          # not https
            {"redirect_uri": "https://app.example.com/cb#frag"},
            {"redirect_uri": "https://user:pw@app.example.com/cb"},
            {"scopes": ("email", "profile")},                        # no openid
            {"scopes": ("openid", "https://mail.google.com/")},      # too broad
            {"cookie_samesite": "None"}, {"cookie_name": "bad name"},
            {"session_ttl_seconds": 10 ** 9},                        # > absolute cap
            {"allowed_emails": ("not-an-email",)},
            {"allowed_hosted_domains": ("not a domain",)},
            {"token_endpoint": "http://oauth2.googleapis.com/token"},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ConfigError): make_config(**overrides)

    def test_localhost_http_redirect_allowed_for_development(self):
        config = make_config(redirect_uri="http://localhost:8000/callback")
        self.assertEqual(config.redirect_uri, "http://localhost:8000/callback")

class PkceAndStateTests(unittest.TestCase):
    def test_code_verifier_and_challenge(self):
        verifier = generate_code_verifier()
        self.assertTrue(43 <= len(verifier) <= 128)
        expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        self.assertEqual(code_challenge_for(verifier), expected)
        self.assertNotEqual(generate_code_verifier(), generate_code_verifier())
        for bad in ("short", "x" * 200, "has spaces in it " + "x" * 40):
            with self.subTest(bad=bad), self.assertRaises(OAuthError): code_challenge_for(bad)

    def test_state_single_use_expiry_and_hash_only_storage(self):
        clock = FakeClock()
        store = StateStore(ttl_seconds=600, clock=clock)
        state, pending = store.create("/next")
        self.assertNotIn(state, store._pending)  # only the hash is stored
        self.assertEqual(store.consume(state).redirect_after, "/next")
        with self.assertRaises(StateError):      # replay
            store.consume(state)
        with self.assertRaises(StateError):      # unknown
            store.consume("never-issued")
        state2, _ = store.create("/")
        clock.advance(601)
        with self.assertRaises(StateError):      # expired
            store.consume(state2)
        self.assertEqual(len(store), 0)

    def test_redirect_after_open_redirect_guard(self):
        self.assertEqual(validate_redirect_after(None), "/")
        self.assertEqual(validate_redirect_after("/a/b?x=1"), "/a/b?x=1")
        for bad in ("https://evil.example", "//evil.example", "/\\evil",
                    "dashboard", "/ok\r\nSet-Cookie: x", "/" + "x" * 600):
            with self.subTest(bad=bad), self.assertRaises(OAuthError): validate_redirect_after(bad)

class AuthorizationUrlTests(unittest.TestCase):
    def test_url_contains_pkce_state_nonce_and_no_secret(self):
        service, _ = make_service()
        request, params = start(service)
        self.assertTrue(request.url.startswith("https://accounts.google.com/o/oauth2/v2/auth?"))
        self.assertEqual(params["client_id"], CLIENT_ID)
        self.assertEqual(params["redirect_uri"], REDIRECT)
        self.assertEqual(params["response_type"], "code")
        self.assertEqual(params["scope"], "openid email profile")
        self.assertEqual(params["code_challenge_method"], "S256")
        self.assertTrue(params["state"] and params["nonce"])
        self.assertNotIn("test-secret", request.url)
        self.assertNotIn("code_verifier", params)
        # The challenge must match the verifier kept server-side.
        pending = service._states._pending[hashlib.sha256(params["state"].encode()).hexdigest()]
        self.assertEqual(params["code_challenge"], code_challenge_for(pending.code_verifier))
        self.assertEqual(str(request), request.url)
        _, second = start(service)  # each attempt gets fresh state + nonce
        self.assertNotEqual(params["state"], second["state"])
        self.assertNotEqual(params["nonce"], second["nonce"])
        hd_service, _ = make_service(config=make_config(allowed_hosted_domains=("example.com",)))
        self.assertEqual(start(hd_service)[1]["hd"], "example.com")

class CallbackTests(unittest.TestCase):
    def test_full_login_creates_user_session_and_cookie(self):
        transport = FakeTransport()
        service, clock = make_service(transport=transport)
        result = login(service, clock, user_agent="TestBrowser/1.0", ip="203.0.113.7")
        self.assertTrue(result.is_new_user)
        self.assertEqual(result.user.email, "user@example.com")  # normalized
        self.assertEqual(result.user.google_sub, "google-sub-123")
        self.assertEqual(result.redirect_after, "/dashboard")
        self.assertTrue(result.session_token.startswith("cra_"))
        self.assertIn("HttpOnly", result.cookie_header)
        self.assertIn("SameSite=Lax", result.cookie_header)
        self.assertIn("Secure", result.cookie_header)
        self.assertIn(result.session_token, result.cookie_header)
        # Exchange used PKCE verifier + exact redirect, never a password.
        call = transport.calls[0]
        self.assertEqual(call["code"], "auth-code")
        self.assertEqual(call["redirect_uri"], REDIRECT)
        self.assertTrue(43 <= len(call["code_verifier"]) <= 128)
        self.assertNotIn("password", call)
        # Session resolves back to the user; public dict hides the token.
        self.assertEqual(service.current_user(result.session_token).id, result.user.id)
        self.assertNotIn(result.session_token, json.dumps(result.to_public_dict()))
        self.assertNotIn(result.session_token, repr(result))

    def test_second_login_updates_user_instead_of_duplicating(self):
        service, clock = make_service()
        first = login(service, clock)
        clock.advance(3600)
        second = login(service, clock, {"name": "Renamed User"})
        self.assertFalse(second.is_new_user)
        self.assertEqual(first.user.id, second.user.id)
        self.assertEqual(second.user.name, "Renamed User")
        self.assertEqual(second.user.login_count, 2)
        self.assertEqual(len(service.users), 1)
        self.assertNotEqual(first.session_token, second.session_token)

    def test_callback_replay_and_bad_state_rejected(self):
        service, clock = make_service()
        request, params = start(service)
        service._verifier.claims = valid_claims(clock, nonce=params["nonce"])
        service.handle_callback("code", params["state"])
        with self.assertRaises(StateError):   # same state twice = replay
            service.handle_callback("code", params["state"])
        with self.assertRaises(StateError):   # forged state (CSRF)
            service.handle_callback("code", "forged-state")
        with self.assertRaises(OAuthError):   # missing code
            service.handle_callback("", params["state"])

    def test_expired_state_rejected_before_exchange(self):
        transport = FakeTransport()
        service, clock = make_service(transport=transport)
        _, params = start(service)
        clock.advance(601)
        with self.assertRaises(StateError): service.handle_callback("code", params["state"])
        self.assertEqual(transport.calls, [])  # code never exchanged

    def test_provider_error_and_missing_params(self):
        service, _ = make_service()
        with self.assertRaises(OAuthError):
            service.handle_callback_params({"error": "access_denied", "error_description": "user said no"})
        with self.assertRaises(AuthError): service.handle_callback_params({})
        with self.assertRaises(AuthError):
            service.handle_callback_params({"code": "x"})  # no state

    def test_token_exchange_failures(self):
        clock = FakeClock()
        cases = [
            FakeTransport(response={"error": "invalid_grant"}),
            FakeTransport(response={"access_token": "only"}),   # no id_token
            FakeTransport(error=RuntimeError("boom")),
            FakeTransport(error=TokenExchangeError("HTTP 400")),
        ]
        for transport in cases:
            with self.subTest(transport=transport):
                service, _ = make_service(clock=clock, transport=transport)
                with self.assertRaises(AuthError): login(service, clock)
                self.assertEqual(len(service.users), 0)

    def test_verifier_failure_creates_no_user_or_session(self):
        service, clock = make_service(verifier=FakeVerifier(error=IdTokenError("bad signature")))
        with self.assertRaises(IdTokenError): login(service, clock)
        self.assertEqual(len(service.users), 0)
        self.assertEqual(len(service.sessions), 0)

class ClaimsValidationTests(unittest.TestCase):
    def assert_claims_rejected(self, overrides, config=None, nonce="nonce-1"):
        clock = FakeClock()
        claims = valid_claims(clock, nonce="nonce-1")
        claims.update(overrides)
        with self.assertRaises(IdTokenError):
            validate_id_token_claims(claims, config or make_config(), nonce=nonce, now=clock.now)

    def test_valid_claims_pass_and_normalize(self):
        clock = FakeClock()
        claims = validate_id_token_claims(
            valid_claims(clock, email_verified="true"), make_config(),
            nonce="nonce-1", now=clock.now)
        self.assertEqual(claims["email"], "user@example.com")
        self.assertIs(claims["email_verified"], True)

    def test_bad_claims_rejected(self):
        clock = FakeClock()
        cases = [
            {"iss": "https://evil.example"}, {"iss": None},
            {"aud": "someone-else"}, {"aud": ["a", "b"]},
            {"azp": "someone-else"},
            {"exp": clock.now - 3600}, {"exp": "tomorrow"}, {"exp": None},
            {"iat": clock.now + 3600},
            {"sub": ""}, {"sub": None}, {"sub": "x" * 300},
            {"email": "not-an-email"}, {"email": None},
            {"email_verified": False}, {"email_verified": None},
            {"nonce": "different"}, {"nonce": None},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides): self.assert_claims_rejected(overrides)

    def test_allowlist_enforcement(self):
        hd_config = make_config(allowed_hosted_domains=("example.com",))
        self.assert_claims_rejected({}, config=hd_config)            # no hd
        self.assert_claims_rejected({"hd": "other.org"}, config=hd_config)
        clock = FakeClock()
        ok = validate_id_token_claims(
            valid_claims(clock, hd="Example.com"), hd_config,
            nonce="nonce-1", now=clock.now)
        self.assertEqual(ok["hd"], "Example.com")
        email_config = make_config(allowed_emails=("boss@example.com",))
        self.assert_claims_rejected({}, config=email_config)

    def test_service_revalidates_claims_from_injected_verifier(self):
        # Even if a verifier returns unverified-email claims, login fails.
        service, clock = make_service()
        with self.assertRaises(IdTokenError): login(service, clock, {"email_verified": False})
        self.assertEqual(len(service.users), 0)

class UserStoreTests(unittest.TestCase):
    def test_email_change_and_conflict(self):
        store, clock = InMemoryUserStore(), FakeClock()
        user, created = store.upsert_from_claims(valid_claims(clock), clock.now)
        self.assertTrue(created)
        moved, _ = store.upsert_from_claims(valid_claims(clock, email="new@example.com"), clock.now)
        self.assertEqual(moved.id, user.id)
        self.assertIsNone(store.get_by_email("user@example.com"))
        self.assertEqual(store.get_by_email("NEW@example.com").id, user.id)
        # Same email under a different Google sub must not take over.
        with self.assertRaises(AccountConflictError):
            store.upsert_from_claims(
                valid_claims(clock, sub="attacker-sub", email="new@example.com"),
                clock.now)

    def test_returned_users_are_copies_and_picture_is_sanitized(self):
        store, clock = InMemoryUserStore(), FakeClock()
        user, _ = store.upsert_from_claims(
            valid_claims(clock, picture="javascript:alert(1)", name="  A\x01B  "),
            clock.now)
        self.assertIsNone(user.picture)
        self.assertEqual(user.name, "AB")
        user.email = "mutated@example.com"
        self.assertEqual(store.get_by_id(user.id).email, "user@example.com")

class SessionTests(unittest.TestCase):
    def make_manager(self, clock=None, **kw):
        clock = clock or FakeClock()
        values = {"ttl_seconds": 3600, "idle_seconds": 600, "absolute_seconds": 7200, "clock": clock}
        values.update(kw)
        return SessionManager(**values), clock

    def test_create_validate_and_hash_only_storage(self):
        manager, _ = self.make_manager()
        issued = manager.create("user-1", user_agent="UA", ip="198.51.100.2")
        self.assertRegex(issued.token, r"^cra_[A-Za-z0-9_\-]{40,}$")
        self.assertNotIn(issued.token, manager._by_hash)
        self.assertIn(hashlib.sha256(issued.token.encode()).hexdigest(), manager._by_hash)
        self.assertNotIn(issued.token, repr(issued))
        session = manager.validate(issued.token)
        self.assertEqual(session.user_id, "user-1")
        self.assertNotIn("198.51.100.2", repr(session))  # ip stored hashed
        for bad in (None, "", "cra_short", "forged-token-value", 12345):
            self.assertIsNone(manager.validate(bad))
        with self.assertRaises(SessionError): manager.create("")

    def test_idle_and_absolute_expiry(self):
        manager, clock = self.make_manager()
        idle = manager.create("user-1")
        clock.advance(601)                       # past idle window, no touch
        self.assertIsNone(manager.validate(idle.token))
        active = manager.create("user-2")
        for _ in range(30):                      # keep touching: renewal works
            clock.advance(300)
            if manager.validate(active.token) is None: break
        # ...but the absolute cap (7200s from creation) still kills it.
        self.assertIsNone(manager.validate(active.token))

    def test_sliding_renewal_extends_expiry(self):
        manager, clock = self.make_manager(idle_seconds=10_000)
        issued = manager.create("user-1")
        original_expiry = issued.session.expires_at
        clock.advance(2000)                      # > half the TTL elapsed
        renewed = manager.validate(issued.token)
        self.assertGreater(renewed.expires_at, original_expiry)
        self.assertEqual(renewed.last_seen_at, clock.now)
        untouched = manager.validate(issued.token, touch=False)
        self.assertEqual(untouched.last_seen_at, clock.now)

    def test_revoke_rotate_and_revoke_all(self):
        manager, _ = self.make_manager()
        first = manager.create("user-1")
        second = manager.create("user-1")
        other = manager.create("user-2")
        rotated = manager.rotate(first.token)
        self.assertIsNotNone(rotated)
        self.assertNotEqual(rotated.token, first.token)
        self.assertIsNone(manager.validate(first.token))     # old token dead
        self.assertIsNotNone(manager.validate(rotated.token))
        self.assertTrue(manager.revoke(second.token))
        self.assertFalse(manager.revoke(second.token))       # already revoked
        self.assertIsNone(manager.validate(second.token))
        self.assertEqual(manager.revoke_all_for_user("user-1"), 1)
        self.assertIsNone(manager.validate(rotated.token))
        self.assertIsNotNone(manager.validate(other.token))  # untouched
        self.assertIsNone(manager.rotate("cra_" + "x" * 43))

    def test_session_cap_revokes_oldest(self):
        manager, _ = self.make_manager(max_sessions_per_user=2)
        tokens = [manager.create("user-1").token for _ in range(3)]
        self.assertIsNone(manager.validate(tokens[0]))
        self.assertIsNotNone(manager.validate(tokens[1]))
        self.assertIsNotNone(manager.validate(tokens[2]))
        self.assertEqual(len(manager.active_sessions("user-1")), 2)

    def test_prune_removes_dead_sessions(self):
        manager, clock = self.make_manager()
        manager.create("user-1")
        manager.create("user-2")
        clock.advance(7201)
        self.assertEqual(manager.prune(), 2)
        self.assertEqual(len(manager), 0)

class CookieTests(unittest.TestCase):
    def test_session_and_clear_cookies(self):
        config, clock = make_config(), FakeClock()
        manager = SessionManager.from_config(config, clock)
        issued = manager.create("user-1")
        cookie = build_session_cookie(config, issued.token, issued.session.expires_at, clock.now)
        for fragment in ("cra_session=cra_", "Path=/", "HttpOnly",
                         "SameSite=Lax", "Secure", "Max-Age=", "Expires="):
            self.assertIn(fragment, cookie)
        clear = build_clear_cookie(config)
        self.assertIn("cra_session=;", clear)
        self.assertIn("Max-Age=0", clear)
        self.assertIn("HttpOnly", clear)
        with self.assertRaises(SessionError):
            build_session_cookie(config, "bad;token", clock.now + 60, clock.now)

    def test_cookie_parsing_and_extraction(self):
        config = make_config()
        token = "cra_" + "a" * 43
        header = f"theme=dark; cra_session={token}; cra_session=second"
        self.assertEqual(extract_session_token(config, header), token)
        self.assertEqual(parse_cookies('a="quoted value"; b=2'), {"a": "quoted value", "b": "2"})
        self.assertIsNone(extract_session_token(config, "cra_session=short"))
        self.assertIsNone(extract_session_token(config, None))
        self.assertEqual(parse_cookies(""), {})

    def test_logout_and_cookie_current_user(self):
        service, clock = make_service()
        result = login(service, clock)
        header = f"cra_session={result.session_token}"
        self.assertEqual(service.current_user_from_cookie(header).id, result.user.id)
        clear = service.logout(result.session_token)
        self.assertIn("Max-Age=0", clear)
        self.assertIsNone(service.current_user(result.session_token))
        with self.assertRaises(SessionError): service.require_user(result.session_token)
        # logout_everywhere kills every device session for the user.
        again = login(service, clock)
        self.assertEqual(service.logout_everywhere(result.user.id), 1)
        self.assertIsNone(service.current_user(again.session_token))

class RateLimitTests(unittest.TestCase):
    def test_limiter_window_and_reset(self):
        clock = FakeClock()
        limiter = RateLimiter(max_attempts=3, window_seconds=600, clock=clock)
        for _ in range(3):
            limiter.check("203.0.113.9")
            limiter.record("203.0.113.9")
        with self.assertRaises(RateLimitError) as caught: limiter.check("203.0.113.9")
        self.assertTrue(0 < caught.exception.retry_after <= 600)
        limiter.check("198.51.100.1")            # other clients unaffected
        clock.advance(601)                       # window slides past
        limiter.check("203.0.113.9")
        limiter.record("203.0.113.9")
        limiter.reset("203.0.113.9")
        self.assertEqual(limiter.attempts("203.0.113.9"), 0)

    def test_callback_failures_are_limited_then_success_resets(self):
        clock = FakeClock()
        service, _ = make_service(clock=clock, callback_rate_limiter=RateLimiter(3, 600, clock=clock))
        for _ in range(3):
            with self.assertRaises(StateError): service.handle_callback("code", "forged", client_key="ip-1")
        with self.assertRaises(RateLimitError): service.handle_callback("code", "forged", client_key="ip-1")
        clock.advance(601)
        result = login(service, clock, client_key="ip-1")
        self.assertEqual(result.user.email, "user@example.com")
        self.assertEqual(service._callback_limiter.attempts("ip-1"), 0)

    def test_authorization_starts_are_limited(self):
        clock = FakeClock()
        service, _ = make_service(clock=clock, start_rate_limiter=RateLimiter(2, 600, clock=clock))
        start(service, client_key="ip-2")
        start(service, client_key="ip-2")
        with self.assertRaises(RateLimitError): start(service, client_key="ip-2")
        start(service, client_key="ip-3")        # different client fine

class UrllibTransportTests(unittest.TestCase):
    """The production transport, with urlopen mocked: still no network."""

    def exchange(self, fake_urlopen):
        transport = UrllibTokenTransport()
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            return transport.exchange_code(
                token_endpoint="https://oauth2.googleapis.com/token", code="the-code",
                code_verifier="v" * 50, redirect_uri=REDIRECT, client_id=CLIENT_ID,
                client_secret="test-secret", timeout=7)

    def test_posts_form_and_parses_json(self):
        captured = {}
        def fake_urlopen(request, timeout):
            captured.update(data=request.data, timeout=timeout,
                            ctype=request.headers.get("Content-type"))
            return io.BytesIO(json.dumps({"id_token": "a.b.c"}).encode())
        self.assertEqual(self.exchange(fake_urlopen), {"id_token": "a.b.c"})
        form = dict(urllib.parse.parse_qsl(captured["data"].decode()))
        self.assertEqual(form["grant_type"], "authorization_code")
        self.assertEqual(form["code"], "the-code")
        self.assertEqual(form["code_verifier"], "v" * 50)
        self.assertEqual(captured["timeout"], 7)
        self.assertEqual(captured["ctype"], "application/x-www-form-urlencoded")

    def test_http_and_network_errors_become_token_exchange_errors(self):
        def http_error(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", None,
                                         io.BytesIO(b'{"error": "invalid_grant"}'))
        with self.assertRaises(TokenExchangeError) as caught:
            self.exchange(http_error)
        self.assertIn("invalid_grant", str(caught.exception))
        self.assertNotIn("test-secret", str(caught.exception))
        def network_error(request, timeout): raise urllib.error.URLError("down")
        with self.assertRaises(TokenExchangeError): self.exchange(network_error)

    def test_plain_callables_accepted_as_transport_and_verifier(self):
        clock = FakeClock()
        service, _ = make_service(
            clock=clock, transport=lambda **kw: {"id_token": "x.y.z"},
            verifier=lambda token, *, nonce: valid_claims(clock, nonce=nonce))
        self.assertEqual(login(service, clock).user.email, "user@example.com")

def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

class JwtVerifierTests(unittest.TestCase):
    """Real RS256 verification against a locally generated RSA key."""

    @classmethod
    def setUpClass(cls):
        # Mersenne primes give a >2048-bit modulus with no keygen search.
        p, q = 2 ** 1279 - 1, 2 ** 2203 - 1
        cls.modulus, cls.exponent = p * q, 65537
        cls.private = pow(cls.exponent, -1, (p - 1) * (q - 1))
        cls.kid = "test-key-1"
        cls.jwks = {"keys": [{
            "kty": "RSA", "use": "sig", "alg": "RS256", "kid": cls.kid,
            "n": b64url(cls.modulus.to_bytes(
                (cls.modulus.bit_length() + 7) // 8, "big")),
            "e": b64url(cls.exponent.to_bytes(3, "big")),
        }]}

    def sign(self, claims, header=None, key=None):
        header = header or {"alg": "RS256", "typ": "JWT", "kid": self.kid}
        signing_input = ".".join([b64url(json.dumps(header).encode()), b64url(json.dumps(claims).encode())])
        key_size = (self.modulus.bit_length() + 7) // 8
        digest_info = bytes.fromhex(
            "3031300d060960864801650304020105000420") + hashlib.sha256(
                signing_input.encode()).digest()
        encoded = (b"\x00\x01" + b"\xff" * (key_size - len(digest_info) - 3) + b"\x00" + digest_info)
        signature = pow(int.from_bytes(encoded, "big"), key or self.private, self.modulus)
        return signing_input + "." + b64url(signature.to_bytes(key_size, "big"))

    def make_verifier(self, clock, jwks=None):
        self.fetch_calls = []

        def fetcher(uri, timeout):
            self.fetch_calls.append(uri)
            return jwks if jwks is not None else self.jwks

        return GoogleIdTokenVerifier(make_config(), jwks_fetcher=fetcher, clock=clock)

    def test_valid_token_verifies_and_keys_are_cached(self):
        clock = FakeClock()
        verifier = self.make_verifier(clock)
        token = self.sign(valid_claims(clock))
        claims = verifier.verify(token, nonce="nonce-1")
        self.assertEqual(claims["sub"], "google-sub-123")
        verifier.verify(token, nonce="nonce-1")
        self.assertEqual(len(self.fetch_calls), 1)   # second time: cache

    def test_tampered_and_forged_tokens_rejected(self):
        clock = FakeClock()
        verifier = self.make_verifier(clock)
        token = self.sign(valid_claims(clock))
        head, payload, signature = token.split(".")
        forged_claims = valid_claims(clock, email="attacker@example.com")
        tampered = ".".join([head, b64url(json.dumps(forged_claims).encode()), signature])
        wrong_key = self.sign(valid_claims(clock), key=self.private + 2)
        for bad in (tampered, wrong_key, "not-a-jwt", head + "." + payload, token + "x", ""):
            with self.subTest(bad=bad[:40]), self.assertRaises(IdTokenError):
                verifier.verify(bad, nonce="nonce-1")

    def test_alg_confusion_and_unknown_kid_rejected(self):
        clock = FakeClock()
        verifier = self.make_verifier(clock)
        for header in ({"alg": "none", "typ": "JWT", "kid": self.kid},
                       {"alg": "HS256", "typ": "JWT", "kid": self.kid},
                       {"alg": "RS256", "typ": "JWT", "kid": "unknown-kid"},
                       {"alg": "RS256", "typ": "JWT"}):
            token = self.sign(valid_claims(clock), header=header)
            with self.subTest(header=header), self.assertRaises(IdTokenError):
                verifier.verify(token, nonce="nonce-1")

    def test_expired_token_and_unusable_jwks_rejected(self):
        clock = FakeClock()
        verifier = self.make_verifier(clock)
        expired = self.sign(valid_claims(clock, exp=clock.now - 3600))
        with self.assertRaises(IdTokenError): verifier.verify(expired, nonce="nonce-1")
        small_key_jwks = {"keys": [{
            "kty": "RSA", "kid": self.kid,
            "n": b64url((2 ** 511).to_bytes(64, "big")), "e": b64url(b"\x01\x00\x01")}]}
        weak = self.make_verifier(clock, jwks=small_key_jwks)
        with self.assertRaises(IdTokenError): weak.verify(self.sign(valid_claims(clock)), nonce="nonce-1")
        broken = self.make_verifier(clock, jwks={"keys": "nope"})
        with self.assertRaises(IdTokenError): broken.verify(self.sign(valid_claims(clock)), nonce="nonce-1")

class PasswordRejectionTests(unittest.TestCase):
    def test_no_password_anywhere(self):
        self.assertNotIn("password", [f.name for f in fields(User)])
        self.assertNotIn("password", [f.name for f in fields(GoogleOAuthConfig)])
        service, _ = make_service()
        for attempt in (lambda: login_with_password("a@example.com", "hunter2"),
                        lambda: register_with_password("a@example.com", "hunter2"),
                        lambda: service.login_with_password("a@example.com", "x"),
                        lambda: service.register_with_password("a@example.com", "x")):
            with self.assertRaises(PasswordAuthDisabledError): attempt()

if __name__ == "__main__": unittest.main()
