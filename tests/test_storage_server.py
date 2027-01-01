"""Tests for cra.storage and cra.server (stdlib unittest only).
No teammate module is required: Google auth is exercised through an injected
fake handler, and the "auth missing" path is exercised with ``auth_handler``
explicitly set to ``None``.  The HTTP server runs on an ephemeral port.
"""
from __future__ import annotations
import http.client, json, sqlite3, sys, tempfile, threading, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cra.server import RateLimiter, ServerConfig, create_server  # noqa: E402
from cra.storage import (  # noqa: E402
    SCHEMA_VERSION, ConflictError, Database, NotFoundError, ValidationError)
class StorageTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.db = Database(":memory:")
        self.alice = self.db.create_user("Alice@Example.com", "Alice")
        self.bob = self.db.create_user("bob@example.com", "Bob")
    def tearDown(self) -> None:
        self.db.close()
class TestMigrations(StorageTestCase):
    def test_schema_version_and_tables(self) -> None:
        self.assertEqual(self.db.schema_version(), SCHEMA_VERSION)
        self.assertTrue(self.db.ping())
        names = { row[0] for row in self.db._conn.execute("SELECT name FROM sqlite_master WHERE type='table'") }
        self.assertTrue({"users", "sessions", "conversations", "messages", "memories", "approvals", "audit", "schema_migrations"} <= names)
        indexes = {row[0] for row in self.db._conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        self.assertIn("idx_messages_conversation_created", indexes)
        self.assertIn("idx_conversations_user_updated", indexes)
    def test_migrations_idempotent_on_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "cra.db"
            first = Database(path)
            user = first.create_user("keep@example.com")
            first.close()
            second = Database(path)  # must not re-apply or lose data
            try:
                self.assertEqual(second.schema_version(), SCHEMA_VERSION)
                self.assertEqual(second.get_user(user["id"])["email"], "keep@example.com")
            finally:
                second.close()
    def test_foreign_keys_enforced(self) -> None:
        with self.assertRaises(NotFoundError):
            self.db.create_conversation("no-such-user", "orphan")
        with self.assertRaises(sqlite3.IntegrityError):
            with self.db.transaction():
                self.db._conn.execute(
                    "INSERT INTO sessions(id, token_hash, user_id, created_at,"
                    " expires_at) VALUES ('x', 'y', 'ghost', 'now', 'later')"
                )
class TestUsersAndSessions(StorageTestCase):
    def test_email_normalised_and_unique(self) -> None:
        self.assertEqual(self.alice["email"], "alice@example.com")
        with self.assertRaises(ConflictError):
            self.db.create_user("ALICE@example.com")
        with self.assertRaises(ValidationError):
            self.db.create_user("not-an-email")
    def test_upsert_google_user_creates_then_updates(self) -> None:
        created = self.db.upsert_google_user(google_sub="g-1", email="carol@example.com", display_name="Carol")
        updated = self.db.upsert_google_user(google_sub="g-1", email="carol@example.com", display_name="Carol B.")
        self.assertEqual(created["id"], updated["id"])
        self.assertEqual(updated["display_name"], "Carol B.")
        self.assertIsNotNone(updated["last_login_at"])
    def test_session_token_hashed_revoked_and_expired(self) -> None:
        token, session = self.db.create_session(self.alice["id"], ttl_seconds=60)
        self.assertNotIn("token_hash", session)
        stored = self.db._conn.execute("SELECT token_hash FROM sessions WHERE id = ?", (session["id"],)).fetchone()[0]
        self.assertNotEqual(stored, token)
        self.assertEqual(self.db.user_for_token(token)["id"], self.alice["id"])
        self.assertIsNone(self.db.get_session_by_token("wrong-token"))
        self.assertTrue(self.db.revoke_session(token))
        self.assertIsNone(self.db.get_session_by_token(token))
        expired_token, _ = self.db.create_session(self.alice["id"], ttl_seconds=1)
        with self.db.transaction():
            self.db._conn.execute("UPDATE sessions SET expires_at = '2000-01-01T00:00:00+00:00'")
        self.assertIsNone(self.db.get_session_by_token(expired_token))
        self.assertGreaterEqual(self.db.prune_expired_sessions(), 1)
    def test_delete_user_cascades(self) -> None:
        conversation = self.db.create_conversation(self.alice["id"], "bye")
        self.db.create_message(self.alice["id"], conversation["id"], role="user", content="hi")
        token, _ = self.db.create_session(self.alice["id"])
        self.assertTrue(self.db.delete_user(self.alice["id"]))
        self.assertIsNone(self.db.get_session_by_token(token))
        self.assertEqual(self.db.list_conversations(self.alice["id"]), [])
class TestConversationsAndMessages(StorageTestCase):
    def test_crud_and_message_count(self) -> None:
        conversation = self.db.create_conversation(self.alice["id"], "Trip")
        first = self.db.create_message(self.alice["id"], conversation["id"], role="user", content="hello", metadata={"source": "test"},)
        self.db.create_message(self.alice["id"], conversation["id"], role="assistant", content="hi there")
        fetched = self.db.require_conversation(self.alice["id"], conversation["id"])
        self.assertEqual(fetched["message_count"], 2)
        messages = self.db.list_messages(self.alice["id"], conversation["id"])
        self.assertEqual([m["content"] for m in messages], ["hello", "hi there"])
        self.assertEqual(messages[0]["metadata"], {"source": "test"})
        edited = self.db.update_message(self.alice["id"], conversation["id"], first["id"], content="hello!")
        self.assertEqual(edited["content"], "hello!")
        renamed = self.db.update_conversation(self.alice["id"], conversation["id"], title="Trip 2", archived=True)
        self.assertEqual(renamed["title"], "Trip 2")
        self.assertIsNotNone(renamed["archived_at"])
        self.assertEqual(self.db.list_conversations(self.alice["id"]), [])
        self.assertEqual(len(self.db.list_conversations(self.alice["id"], include_archived=True)), 1,)
        self.assertTrue(self.db.delete_message(self.alice["id"], conversation["id"], first["id"]))
        self.assertEqual(self.db.require_conversation(self.alice["id"], conversation["id"]) ["message_count"], 1,)
        self.assertTrue(self.db.delete_conversation(self.alice["id"], conversation["id"]))
    def test_user_isolation(self) -> None:
        conversation = self.db.create_conversation(self.alice["id"], "private")
        message = self.db.create_message(self.alice["id"], conversation["id"], role="user", content="secret")
        self.assertIsNone(self.db.get_conversation(self.bob["id"], conversation["id"]))
        self.assertIsNone(self.db.get_message(self.bob["id"], conversation["id"], message["id"]))
        with self.assertRaises(NotFoundError):
            self.db.create_message(self.bob["id"], conversation["id"], role="user", content="intrusion")
        with self.assertRaises(NotFoundError):
            self.db.update_conversation(self.bob["id"], conversation["id"], title="hijacked")
        self.assertFalse(self.db.delete_conversation(self.bob["id"], conversation["id"]))
        self.assertEqual(self.db.list_conversations(self.bob["id"]), [])
    def test_validation(self) -> None:
        conversation = self.db.create_conversation(self.alice["id"])
        with self.assertRaises(ValidationError):
            self.db.create_message(self.alice["id"], conversation["id"], role="narrator", content="x")
        with self.assertRaises(ValidationError):
            self.db.create_message(self.alice["id"], conversation["id"], role="user", content="   ")
        with self.assertRaises(ValidationError):
            self.db.list_conversations(self.alice["id"], limit=0)
        # Oversized limits are clamped, not honoured literally.
        self.db.create_conversation(self.alice["id"], "second")
        self.assertEqual(len(self.db.list_conversations(self.alice["id"], limit=10_000)), 2)
class TestMemoriesApprovalsAudit(StorageTestCase):
    def test_memory_upsert_isolation_and_delete(self) -> None:
        self.db.upsert_memory(self.alice["id"], "city", "Cairo")
        updated = self.db.upsert_memory(self.alice["id"], "city", "Giza")
        self.assertEqual(updated["value"], "Giza")
        self.assertEqual(len(self.db.list_memories(self.alice["id"])), 1)
        self.assertIsNone(self.db.get_memory(self.bob["id"], "city"))
        self.assertTrue(self.db.delete_memory(self.alice["id"], "city"))
        self.assertFalse(self.db.delete_memory(self.alice["id"], "city"))
    def test_approval_lifecycle(self) -> None:
        approval = self.db.create_approval(self.alice["id"], "send_email", payload={"to": "x@example.com"})
        self.assertEqual(approval["status"], "pending")
        self.assertEqual(approval["payload"], {"to": "x@example.com"})
        with self.assertRaises(NotFoundError):  # Bob cannot decide Alice's
            self.db.decide_approval(self.bob["id"], approval["id"], "approved")
        decided = self.db.decide_approval(self.alice["id"], approval["id"], "approved")
        self.assertEqual(decided["status"], "approved")
        with self.assertRaises(ConflictError):  # no double decision
            self.db.decide_approval(self.alice["id"], approval["id"], "rejected")
        stale = self.db.create_approval(self.alice["id"], "old", ttl_seconds=60)
        with self.db.transaction():
            self.db._conn.execute("UPDATE approvals SET expires_at = '2000-01-01T00:00:00+00:00'" " WHERE id = ?", (stale["id"],),)
        with self.assertRaises(ConflictError):
            self.db.decide_approval(self.alice["id"], stale["id"], "approved")
        self.assertEqual(self.db.get_approval(self.alice["id"], stale["id"])["status"], "expired")
    def test_audit_log(self) -> None:
        entry = self.db.log_audit(
            "conversation.create", user_id=self.alice["id"],
            resource_type="conversation", resource_id="c1",
            details={"title": "Trip"},
        )
        self.assertEqual(entry["details"], {"title": "Trip"})
        self.assertEqual(len(self.db.list_audit(self.alice["id"])), 1)
        self.assertEqual(self.db.list_audit(self.bob["id"]), [])
class FakeAuthHandler:
    """Injected stand-in for cra.auth; records how the server calls it."""
    def __init__(self) -> None:
        self.started = 0
        self.callbacks = 0
        self.logged_out = 0
    def start_google_login(self, request) -> dict:
        self.started += 1
        return {"redirect_url": "https://accounts.google.com/o/oauth2/v2/auth?x=1"}
    def handle_google_callback(self, request) -> dict:
        self.callbacks += 1
        if request.query_one("code") != "good-code":
            return {"user": {"google_sub": "g-bad", "email": "bad"}}
        return { "user": { "google_sub": "g-alice", "email": "alice@example.com", "display_name": "Alice", } }
    def logout(self, request) -> None:
        self.logged_out += 1
class ServerTestCase(unittest.TestCase):
    auth_handler: object = None
    config_overrides: dict = {}
    def setUp(self) -> None:
        self.db = Database(":memory:")
        config = ServerConfig(
            database=self.db,
            host="127.0.0.1",
            port=0,  # ephemeral port
            auth_handler=self.auth_handler,
            **self.config_overrides,
        )
        self.server = create_server(config)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.db.close()
    def request(self, method, path, body=None, headers=None, raw_body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        payload = raw_body
        request_headers = dict(headers or {})
        if body is not None:
            payload = json.dumps(body)
            request_headers.setdefault("Content-Type", "application/json")
        connection.request(method, path, body=payload, headers=request_headers)
        response = connection.getresponse()
        data = response.read()
        connection.close()
        parsed = json.loads(data) if data else None
        return response.status, dict(response.getheaders()), parsed
    def login(self, email="alice@example.com"):
        user = self.db.upsert_google_user(google_sub=f"g-{email}", email=email, display_name="Tester")
        token, _ = self.db.create_session(user["id"])
        return user, {"Authorization": f"Bearer {token}"}, token
class TestHealthAndErrors(ServerTestCase):
    def test_health_ready_and_security_headers(self) -> None:
        status, headers, payload = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        self.assertIn("X-Request-Id", headers)
        status, _, payload = self.request("GET", "/ready")
        self.assertEqual(status, 200)
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
    def test_unknown_route_and_method_use_error_envelope(self) -> None:
        status, _, payload = self.request("GET", "/nope")
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")
        self.assertIn("request_id", payload["error"])
        status, headers, payload = self.request("PUT", "/health")
        self.assertEqual(status, 405)
        self.assertIn("GET", headers["Allow"])
    def test_invalid_json_and_wrong_content_type(self) -> None:
        _, auth, _ = self.login()
        status, _, payload = self.request(
            "POST", "/api/conversations", raw_body="{broken",
            headers={**auth, "Content-Type": "application/json"},
        )
        self.assertEqual((status, payload["error"]["code"]), (400, "bad_request"))
        status, _, payload = self.request("POST", "/api/conversations", raw_body="title=x", headers={**auth, "Content-Type": "text/plain"},)
        self.assertEqual(status, 415)
class TestAuthRoutesWithoutHandler(ServerTestCase):
    auth_handler = None  # explicitly disabled: no cra.auth dependency
    def test_google_routes_return_clear_501(self) -> None:
        for path in ("/auth/google/start", "/auth/google/callback?code=x"):
            status, _, payload = self.request("GET", path)
            self.assertEqual(status, 501, path)
            self.assertEqual(payload["error"]["code"], "auth_not_configured")
            self.assertIn("not configured", payload["error"]["message"])
    def test_me_requires_session_and_logout_is_idempotent(self) -> None:
        status, _, payload = self.request("GET", "/auth/me")
        self.assertEqual((status, payload["error"]["code"]), (401, "unauthorized"))
        status, headers, payload = self.request("POST", "/auth/logout")
        self.assertEqual(status, 200)
        self.assertTrue(payload["logged_out"])
        self.assertIn("Max-Age=0", headers["Set-Cookie"])
class TestAuthRoutesWithFakeHandler(ServerTestCase):
    def setUp(self) -> None:
        self.fake = FakeAuthHandler()
        self.auth_handler = self.fake
        super().setUp()
    def test_full_google_flow_sets_cookie_and_me_works(self) -> None:
        status, headers, _ = self.request("GET", "/auth/google/start")
        self.assertEqual(status, 302)
        self.assertIn("accounts.google.com", headers["Location"])
        status, _, payload = self.request("GET", "/auth/google/start?format=json")
        self.assertEqual(status, 200)
        self.assertIn("redirect_url", payload)
        status, headers, payload = self.request("GET", "/auth/google/callback?code=good-code")
        self.assertEqual(status, 200)
        self.assertEqual(payload["user"]["email"], "alice@example.com")
        cookie = headers["Set-Cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)
        session_cookie = cookie.split(";")[0]
        status, _, payload = self.request("GET", "/auth/me", headers={"Cookie": session_cookie})
        self.assertEqual(status, 200)
        self.assertEqual(payload["user"]["email"], "alice@example.com")
        self.assertIn("expires_at", payload["session"])
        status, _, payload = self.request("POST", "/auth/logout", headers={"Cookie": session_cookie})
        self.assertEqual(status, 200)
        self.assertTrue(payload["revoked"])
        self.assertEqual(self.fake.logged_out, 1)
        status, _, _ = self.request("GET", "/auth/me", headers={"Cookie": session_cookie})
        self.assertEqual(status, 401)  # revoked session no longer authenticates
        audit = self.db.list_audit(payload_user_id(self.db))
        self.assertTrue(any(row["action"] == "auth.login" for row in audit))
def payload_user_id(db: Database) -> str:
    return db.get_user_by_email("alice@example.com")["id"]
class TestConversationApi(ServerTestCase):
    def test_crud_flow_and_session_isolation(self) -> None:
        _, alice, _ = self.login("alice@example.com")
        _, bob, _ = self.login("bob@example.com")
        status, _, payload = self.request("POST", "/api/conversations", {"title": "Trip"}, alice)
        self.assertEqual(status, 201)
        conversation_id = payload["conversation"]["id"]
        status, _, payload = self.request(
            "POST", f"/api/conversations/{conversation_id}/messages",
            {"role": "user", "content": "hello"}, alice,
        )
        self.assertEqual(status, 201)
        message_id = payload["message"]["id"]
        # Bob sees nothing of Alice's data, through any route.
        for method, path, body in (
            ("GET", f"/api/conversations/{conversation_id}", None),
            ("GET", f"/api/conversations/{conversation_id}/messages", None),
            ("PATCH", f"/api/conversations/{conversation_id}", {"title": "x"}),
            ("DELETE", f"/api/conversations/{conversation_id}", None),
            ("POST", f"/api/conversations/{conversation_id}/messages",
            {"content": "intrusion"}),
        ):
            status, _, _ = self.request(method, path, body, bob)
            self.assertEqual(status, 404, (method, path))
        status, _, payload = self.request("GET", "/api/conversations", headers=bob)
        self.assertEqual(payload["conversations"], [])
        status, _, payload = self.request(
            "PATCH",
            f"/api/conversations/{conversation_id}/messages/{message_id}",
            {"content": "hello again"}, alice,
        )
        self.assertEqual(payload["message"]["content"], "hello again")
        status, _, payload = self.request("GET", f"/api/conversations/{conversation_id}/messages", headers=alice)
        self.assertEqual(len(payload["messages"]), 1)
        status, _, _ = self.request("DELETE", f"/api/conversations/{conversation_id}/messages/{message_id}", headers=alice,)
        self.assertEqual(status, 204)
        status, _, _ = self.request("DELETE", f"/api/conversations/{conversation_id}", headers=alice)
        self.assertEqual(status, 204)
        status, _, _ = self.request("GET", f"/api/conversations/{conversation_id}", headers=alice)
        self.assertEqual(status, 404)
    def test_unauthenticated_and_validation_errors(self) -> None:
        status, _, _ = self.request("GET", "/api/conversations")
        self.assertEqual(status, 401)
        _, alice, _ = self.login()
        _, _, payload = self.request("POST", "/api/conversations", {"title": "T"}, alice)
        conversation_id = payload["conversation"]["id"]
        status, _, payload = self.request("POST", f"/api/conversations/{conversation_id}/messages", {"role": "user", "content": ""}, alice,)
        self.assertEqual((status, payload["error"]["code"]), (400, "validation_error"))
    def test_memories_approvals_audit_endpoints(self) -> None:
        user, alice, _ = self.login()
        status, _, payload = self.request("POST", "/api/memories", {"key": "city", "value": "Cairo"}, alice)
        self.assertEqual(status, 201)
        status, _, payload = self.request("GET", "/api/memories", headers=alice)
        self.assertEqual(payload["memories"][0]["value"], "Cairo")
        status, _, _ = self.request("DELETE", "/api/memories/city", headers=alice)
        self.assertEqual(status, 204)
        approval = self.db.create_approval(user["id"], "send_email")
        status, _, payload = self.request("POST", f"/api/approvals/{approval['id']}/decision", {"decision": "approved"}, alice,)
        self.assertEqual(payload["approval"]["status"], "approved")
        status, _, payload = self.request("POST", f"/api/approvals/{approval['id']}/decision", {"decision": "rejected"}, alice,)
        self.assertEqual(status, 409)
        status, _, payload = self.request("GET", "/api/audit", headers=alice)
        self.assertTrue(any(r["action"] == "approval.decide" for r in payload["audit"]))
class TestLimits(ServerTestCase):
    config_overrides = { "max_body_bytes": 64, "rate_limit_requests": 3, "rate_limit_window_seconds": 60.0, }
    def test_body_size_limit(self) -> None:
        _, alice, _ = self.login()
        status, _, payload = self.request("POST", "/api/conversations", {"title": "x" * 200}, alice)
        self.assertEqual(status, 413)
        self.assertEqual(payload["error"]["code"], "payload_too_large")
    def test_rate_limit_with_retry_after(self) -> None:
        # /health is exempt; the 4th limited request is rejected.
        for _ in range(5):
            status, _, _ = self.request("GET", "/health")
            self.assertEqual(status, 200)
        statuses = [self.request("GET", "/auth/me")[0] for _ in range(4)]
        self.assertEqual(statuses[:3], [401, 401, 401])
        status, headers, payload = self.request("GET", "/auth/me")
        self.assertEqual(status, 429)
        self.assertEqual(payload["error"]["code"], "rate_limited")
        self.assertIn("Retry-After", headers)
        self.assertEqual(headers["X-RateLimit-Limit"], "3")
class TestRateLimiterUnit(unittest.TestCase):
    def test_window_slides(self) -> None:
        limiter = RateLimiter(limit=2, window_seconds=10)
        with mock.patch("cra.server.time.monotonic", return_value=100.0):
            self.assertTrue(limiter.check("ip")[0])
            self.assertTrue(limiter.check("ip")[0])
            allowed, remaining, retry = limiter.check("ip")
            self.assertFalse(allowed)
            self.assertEqual(remaining, 0)
            self.assertGreater(retry, 0)
            self.assertTrue(limiter.check("other-ip")[0])  # per-key isolation
        with mock.patch("cra.server.time.monotonic", return_value=111.0):
            self.assertTrue(limiter.check("ip")[0])
if __name__ == "__main__":
    unittest.main(verbosity=2)
