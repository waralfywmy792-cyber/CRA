"""SQLite storage for the CRA assistant (Python 3.11+, stdlib only).
One Database owns one connection guarded by a re-entrant lock (safe to share
across ThreadingHTTPServer threads). Schema changes are versioned migrations
applied in transactions and recorded in ``schema_migrations``. Every
user-owned helper takes the owning ``user_id`` explicitly, so isolation is
enforced here, not only in HTTP. Session tokens are stored only as SHA-256
hashes; rows are returned as JSON-ready dicts.
"""
from __future__ import annotations
import hashlib, json, re, secrets, sqlite3, threading, uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence
__all__ = ["Database", "StorageError", "ValidationError", "NotFoundError", "ConflictError", "SCHEMA_VERSION", "utcnow_iso",]
SCHEMA_VERSION = 3
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_MESSAGE_ROLES = ("system", "user", "assistant", "tool")
_APPROVAL_STATUSES = ("pending", "approved", "rejected", "expired")
_MAX_TITLE = 300
_MAX_CONTENT = 200_000
_MAX_MEMORY_VALUE = 50_000

class StorageError(Exception):
    """Base class for storage-layer failures."""
code = "storage_error"

class ValidationError(StorageError):
    code = "validation_error"
class NotFoundError(StorageError):
    code = "not_found"
class ConflictError(StorageError):
    code = "conflict"
def utcnow() -> datetime:
    return datetime.now(timezone.utc)
def utcnow_iso() -> str:
    return utcnow().isoformat(timespec="seconds")
def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")
def _new_id() -> str:
    return uuid.uuid4().hex
def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
def _clamp_limit(limit: Any, default: int = 50, maximum: int = 200) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        raise ValidationError("limit must be an integer")
    if value < 1:
        raise ValidationError("limit must be at least 1")
    return min(value, maximum)
def _clamp_offset(offset: Any) -> int:
    try:
        value = int(offset)
    except (TypeError, ValueError):
        raise ValidationError("offset must be an integer")
    if value < 0:
        raise ValidationError("offset must not be negative")
    return value
def _clean_text(value: Any, field: str, *, maximum: int, required: bool = True) -> str:
    if value is None:
        if required:
            raise ValidationError(f"{field} is required")
        return ""
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be a string")
    cleaned = value.strip()
    if required and not cleaned:
        raise ValidationError(f"{field} must not be empty")
    if len(cleaned) > maximum:
        raise ValidationError(f"{field} exceeds {maximum} characters")
    return cleaned
def _dump_json(value: Any, field: str) -> str:
    if value is None:
        return "{}"
    if not isinstance(value, dict):
        raise ValidationError(f"{field} must be a JSON object")
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field} is not JSON serialisable") from exc
def _load_json(raw: Optional[str]) -> dict:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}
# Migrations.  Each entry is applied once, in order, inside a transaction.
# Never edit a shipped migration; append a new one instead.
_MIGRATIONS: Sequence[tuple[int, str, str]] = (
    (
        1,
        "core_tables",
        """
        CREATE TABLE users (
            id            TEXT PRIMARY KEY,
            email         TEXT NOT NULL UNIQUE COLLATE NOCASE,
            display_name  TEXT NOT NULL DEFAULT '',
            avatar_url    TEXT NOT NULL DEFAULT '',
            google_sub    TEXT UNIQUE,
            created_at    TEXT NOT NULL,
            updated_at    TEXT NOT NULL,
            last_login_at TEXT
        );
        CREATE TABLE sessions (
            id         TEXT PRIMARY KEY,
            token_hash TEXT NOT NULL UNIQUE,
            user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            user_agent TEXT NOT NULL DEFAULT '',
            ip_address TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            revoked_at TEXT
        );
        CREATE TABLE conversations (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            title       TEXT NOT NULL DEFAULT 'New conversation',
            created_at  TEXT NOT NULL,
            updated_at  TEXT NOT NULL,
            archived_at TEXT
        );
        CREATE TABLE messages (
            id              TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL
                REFERENCES conversations(id) ON DELETE CASCADE,
            user_id         TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            role            TEXT NOT NULL
                CHECK (role IN ('system','user','assistant','tool')),
            content         TEXT NOT NULL,
            metadata_json   TEXT NOT NULL DEFAULT '{}',
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL
        );
        CREATE TABLE memories (
            id         TEXT PRIMARY KEY,
            user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            key        TEXT NOT NULL,
            value      TEXT NOT NULL,
            kind       TEXT NOT NULL DEFAULT 'fact',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (user_id, key)
        );
        CREATE TABLE approvals (
            id              TEXT PRIMARY KEY,
            user_id         TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            conversation_id TEXT
                REFERENCES conversations(id) ON DELETE SET NULL,
            action          TEXT NOT NULL,
            payload_json    TEXT NOT NULL DEFAULT '{}',
            status          TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending','approved','rejected','expired')),
            created_at      TEXT NOT NULL,
            expires_at      TEXT,
            decided_at      TEXT
        );
        CREATE TABLE audit (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id       TEXT REFERENCES users(id) ON DELETE SET NULL,
            action        TEXT NOT NULL,
            resource_type TEXT NOT NULL DEFAULT '',
            resource_id   TEXT NOT NULL DEFAULT '',
            details_json  TEXT NOT NULL DEFAULT '{}',
            ip_address    TEXT NOT NULL DEFAULT '',
            created_at    TEXT NOT NULL
        );
        """,
    ),
    (
        2,
        "indexes",
        """
        CREATE INDEX idx_sessions_user ON sessions(user_id);
        CREATE INDEX idx_sessions_expires ON sessions(expires_at);
        CREATE INDEX idx_conversations_user_updated
            ON conversations(user_id, updated_at DESC);
        CREATE INDEX idx_messages_conversation_created
            ON messages(conversation_id, created_at, id);
        CREATE INDEX idx_messages_user ON messages(user_id);
        CREATE INDEX idx_memories_user ON memories(user_id, updated_at DESC);
        CREATE INDEX idx_approvals_user_status
            ON approvals(user_id, status, created_at DESC);
        CREATE INDEX idx_audit_user_created ON audit(user_id, created_at DESC);
        CREATE INDEX idx_audit_resource ON audit(resource_type, resource_id);
        """,
    ),
    (
        3,
        "conversation_message_count",
        """
        ALTER TABLE conversations
            ADD COLUMN message_count INTEGER NOT NULL DEFAULT 0;
        UPDATE conversations SET message_count = (
            SELECT COUNT(*) FROM messages
            WHERE messages.conversation_id = conversations.id
        );
        """,
    ),
)

class Database:
    """Thread-safe SQLite storage for users, sessions and conversations."""
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
            self._migrate()
    def close(self) -> None:
        with self._lock:
            self._conn.close()
    def __enter__(self) -> "Database":
        return self
    def __exit__(self, *exc: object) -> None:
        self.close()
    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run statements atomically; roll back on any exception."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")
    def _migrate(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version INTEGER PRIMARY KEY, name TEXT NOT NULL,"
            " applied_at TEXT NOT NULL)"
        )
        applied = { row[0] for row in self._conn.execute("SELECT version FROM schema_migrations") }
        for version, name, sql in _MIGRATIONS:
            if version in applied:
                continue
            with self.transaction():
                for statement in sql.split(";"):
                    if statement.strip():
                        self._conn.execute(statement)
                self._conn.execute(
                    "INSERT INTO schema_migrations(version, name, applied_at)"
                    " VALUES (?, ?, ?)",
                    (version, name, utcnow_iso()),
                )
    def schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
            return int(row[0])
    def ping(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1").fetchone()
                return self.schema_version() >= SCHEMA_VERSION
        except sqlite3.Error:
            return False
    @staticmethod
    def _user(row: sqlite3.Row) -> dict:
        return dict(row)
    @staticmethod
    def _session(row: sqlite3.Row) -> dict:
        data = dict(row)
        data.pop("token_hash", None)  # never leak even the hash to callers
        return data
    @staticmethod
    def _message(row: sqlite3.Row) -> dict:
        data = dict(row)
        data["metadata"] = _load_json(data.pop("metadata_json", "{}"))
        return data
    @staticmethod
    def _approval(row: sqlite3.Row) -> dict:
        data = dict(row)
        data["payload"] = _load_json(data.pop("payload_json", "{}"))
        return data
    @staticmethod
    def _audit(row: sqlite3.Row) -> dict:
        data = dict(row)
        data["details"] = _load_json(data.pop("details_json", "{}"))
        return data
    def create_user(self, email: str, display_name: str = "", avatar_url: str = "", google_sub: Optional[str] = None,) -> dict:
        email = _clean_text(email, "email", maximum=320).lower()
        if not _EMAIL_RE.match(email):
            raise ValidationError("email is not a valid address")
        display_name = _clean_text(display_name, "display_name", maximum=200, required=False)
        avatar_url = _clean_text(avatar_url, "avatar_url", maximum=2048, required=False)
        now = utcnow_iso()
        user_id = _new_id()
        try:
            with self.transaction():
                self._conn.execute(
                    "INSERT INTO users(id, email, display_name, avatar_url,"
                    " google_sub, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (user_id, email, display_name, avatar_url, google_sub, now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ConflictError("a user with this email or google_sub exists") from exc
        return self.get_user(user_id)  # type: ignore[return-value]
    def get_user(self, user_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return self._user(row) if row else None
    def get_user_by_email(self, email: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE email = ? COLLATE NOCASE", (str(email).strip(),),).fetchone()
            return self._user(row) if row else None
    def upsert_google_user(self, *, google_sub: str, email: str, display_name: str = "", avatar_url: str = "",) -> dict:
        """Create or refresh the local user behind a verified Google login."""
        google_sub = _clean_text(google_sub, "google_sub", maximum=255)
        email = _clean_text(email, "email", maximum=320).lower()
        if not _EMAIL_RE.match(email):
            raise ValidationError("email is not a valid address")
        now = utcnow_iso()
        with self.transaction():
            row = self._conn.execute(
                "SELECT * FROM users WHERE google_sub = ? OR email = ? COLLATE NOCASE"
                " ORDER BY (google_sub = ?) DESC LIMIT 1",
                (google_sub, email, google_sub),
            ).fetchone()
            if row is None:
                user_id = _new_id()
                self._conn.execute(
                    "INSERT INTO users(id, email, display_name, avatar_url,"
                    " google_sub, created_at, updated_at, last_login_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (user_id, email, display_name or "", avatar_url or "",
                    google_sub, now, now, now),
                )
            else:
                user_id = row["id"]
                self._conn.execute(
                    "UPDATE users SET email = ?, google_sub = ?,"
                    " display_name = CASE WHEN ? <> '' THEN ? ELSE display_name END,"
                    " avatar_url = CASE WHEN ? <> '' THEN ? ELSE avatar_url END,"
                    " updated_at = ?, last_login_at = ? WHERE id = ?",
                    (email, google_sub, display_name or "", display_name or "",
                    avatar_url or "", avatar_url or "", now, now, user_id),
                )
        return self.get_user(user_id)  # type: ignore[return-value]
    def update_user(self, user_id: str, **fields: Any) -> dict:
        allowed = {"display_name": 200, "avatar_url": 2048}
        updates = {key: _clean_text(value, key, maximum=allowed[key], required=False) for key, value in fields.items() if key in allowed}
        if not updates:
            raise ValidationError("no updatable user fields supplied")
        assignments = ", ".join(f"{key} = ?" for key in updates)
        with self.transaction():
            cursor = self._conn.execute(
                f"UPDATE users SET {assignments}, updated_at = ? WHERE id = ?",
                (*updates.values(), utcnow_iso(), user_id),
            )
            if cursor.rowcount == 0:
                raise NotFoundError("user not found")
        return self.get_user(user_id)  # type: ignore[return-value]
    def delete_user(self, user_id: str) -> bool:
        """Delete a user; FK cascades remove sessions/conversations/etc."""
        with self.transaction():
            cursor = self._conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            return cursor.rowcount > 0
    def create_session(
        self,
        user_id: str,
        *,
        ttl_seconds: int = 7 * 24 * 3600,
        user_agent: str = "",
        ip_address: str = "",
    ) -> tuple[str, dict]:
        """Return ``(raw_token, session)``; only the token hash is stored."""
        if ttl_seconds <= 0:
            raise ValidationError("ttl_seconds must be positive")
        if self.get_user(user_id) is None:
            raise NotFoundError("user not found")
        token = secrets.token_urlsafe(48)
        now = utcnow()
        session_id = _new_id()
        with self.transaction():
            self._conn.execute(
                "INSERT INTO sessions(id, token_hash, user_id, user_agent,"
                " ip_address, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, _hash_token(token), user_id,
                str(user_agent)[:500], str(ip_address)[:64],
                _iso(now), _iso(now + timedelta(seconds=ttl_seconds))),
            )
        return token, self.get_session(session_id)  # type: ignore[return-value]
    def get_session(self, session_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return self._session(row) if row else None
    def get_session_by_token(self, token: Optional[str]) -> Optional[dict]:
        """Resolve a raw token to its live session, or ``None``."""
        if not token or not isinstance(token, str):
            return None
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE token_hash = ?", (_hash_token(token),),).fetchone()
            if row is None or row["revoked_at"]:
                return None
            if row["expires_at"] <= utcnow_iso():
                return None
            return self._session(row)
    def user_for_token(self, token: Optional[str]) -> Optional[dict]:
        session = self.get_session_by_token(token)
        if session is None:
            return None
        return self.get_user(session["user_id"])
    def revoke_session(self, token_or_id: str) -> bool:
        now = utcnow_iso()
        with self.transaction():
            cursor = self._conn.execute(
                "UPDATE sessions SET revoked_at = ?"
                " WHERE (id = ? OR token_hash = ?) AND revoked_at IS NULL",
                (now, token_or_id, _hash_token(str(token_or_id))),
            )
            return cursor.rowcount > 0
    def revoke_all_sessions(self, user_id: str) -> int:
        with self.transaction():
            cursor = self._conn.execute(
                "UPDATE sessions SET revoked_at = ?"
                " WHERE user_id = ? AND revoked_at IS NULL",
                (utcnow_iso(), user_id),
            )
            return cursor.rowcount
    def prune_expired_sessions(self) -> int:
        with self.transaction():
            cursor = self._conn.execute("DELETE FROM sessions WHERE expires_at <= ? OR revoked_at IS NOT NULL", (utcnow_iso(),),)
            return cursor.rowcount
    def create_conversation(self, user_id: str, title: str = "") -> dict:
        title = _clean_text(title, "title", maximum=_MAX_TITLE, required=False)
        now = utcnow_iso()
        conversation_id = _new_id()
        try:
            with self.transaction():
                self._conn.execute(
                    "INSERT INTO conversations(id, user_id, title, created_at,"
                    " updated_at) VALUES (?, ?, ?, ?, ?)",
                    (conversation_id, user_id, title or "New conversation", now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise NotFoundError("user not found") from exc
        return self.get_conversation(user_id, conversation_id)  # type: ignore[return-value]
    def get_conversation(self, user_id: str, conversation_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id),).fetchone()
            return dict(row) if row else None
    def require_conversation(self, user_id: str, conversation_id: str) -> dict:
        conversation = self.get_conversation(user_id, conversation_id)
        if conversation is None:
            # Deliberately indistinguishable from "belongs to someone else".
            raise NotFoundError("conversation not found")
        return conversation
    def list_conversations(self, user_id: str, *, limit: Any = 50, offset: Any = 0, include_archived: bool = False,) -> list[dict]:
        clause = "" if include_archived else " AND archived_at IS NULL"
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM conversations WHERE user_id = ?{clause}"
                " ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?",
                (user_id, _clamp_limit(limit), _clamp_offset(offset)),
            ).fetchall()
            return [dict(row) for row in rows]
    def update_conversation(
        self,
        user_id: str,
        conversation_id: str,
        *,
        title: Optional[str] = None,
        archived: Optional[bool] = None,
    ) -> dict:
        updates: dict[str, Any] = {}
        if title is not None:
            updates["title"] = _clean_text(title, "title", maximum=_MAX_TITLE)
        if archived is not None:
            if not isinstance(archived, bool):
                raise ValidationError("archived must be a boolean")
            updates["archived_at"] = utcnow_iso() if archived else None
        if not updates:
            raise ValidationError("no updatable conversation fields supplied")
        assignments = ", ".join(f"{key} = ?" for key in updates)
        with self.transaction():
            cursor = self._conn.execute(
                f"UPDATE conversations SET {assignments}, updated_at = ?"
                " WHERE id = ? AND user_id = ?",
                (*updates.values(), utcnow_iso(), conversation_id, user_id),
            )
            if cursor.rowcount == 0:
                raise NotFoundError("conversation not found")
        return self.require_conversation(user_id, conversation_id)
    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        with self.transaction():
            cursor = self._conn.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id),)
            return cursor.rowcount > 0
    def create_message(self, user_id: str, conversation_id: str, *, role: str, content: str, metadata: Optional[dict] = None,) -> dict:
        if role not in _MESSAGE_ROLES:
            raise ValidationError(f"role must be one of {', '.join(_MESSAGE_ROLES)}")
        content = _clean_text(content, "content", maximum=_MAX_CONTENT)
        metadata_json = _dump_json(metadata, "metadata")
        now = utcnow_iso()
        message_id = _new_id()
        with self.transaction():
            owner = self._conn.execute("SELECT id FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id),).fetchone()
            if owner is None:
                raise NotFoundError("conversation not found")
            self._conn.execute(
                "INSERT INTO messages(id, conversation_id, user_id, role, content,"
                " metadata_json, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (message_id, conversation_id, user_id, role, content,
                metadata_json, now, now),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ?,"
                " message_count = message_count + 1 WHERE id = ?",
                (now, conversation_id),
            )
        return self.get_message(user_id, conversation_id, message_id)  # type: ignore[return-value]
    def get_message(self, user_id: str, conversation_id: str, message_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM messages WHERE id = ? AND conversation_id = ?"
                " AND user_id = ?",
                (message_id, conversation_id, user_id),
            ).fetchone()
            return self._message(row) if row else None
    def list_messages(self, user_id: str, conversation_id: str, *, limit: Any = 100, offset: Any = 0,) -> list[dict]:
        self.require_conversation(user_id, conversation_id)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? AND user_id = ?"
                " ORDER BY created_at ASC, rowid ASC LIMIT ? OFFSET ?",
                (conversation_id, user_id, _clamp_limit(limit, 100, 500),
                _clamp_offset(offset)),
            ).fetchall()
            return [self._message(row) for row in rows]
    def update_message(
        self,
        user_id: str,
        conversation_id: str,
        message_id: str,
        *,
        content: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> dict:
        updates: dict[str, Any] = {}
        if content is not None:
            updates["content"] = _clean_text(content, "content", maximum=_MAX_CONTENT)
        if metadata is not None:
            updates["metadata_json"] = _dump_json(metadata, "metadata")
        if not updates:
            raise ValidationError("no updatable message fields supplied")
        assignments = ", ".join(f"{key} = ?" for key in updates)
        with self.transaction():
            cursor = self._conn.execute(
                f"UPDATE messages SET {assignments}, updated_at = ?"
                " WHERE id = ? AND conversation_id = ? AND user_id = ?",
                (*updates.values(), utcnow_iso(), message_id,
                conversation_id, user_id),
            )
            if cursor.rowcount == 0:
                raise NotFoundError("message not found")
        return self.get_message(user_id, conversation_id, message_id)  # type: ignore[return-value]
    def delete_message(self, user_id: str, conversation_id: str, message_id: str) -> bool:
        with self.transaction():
            cursor = self._conn.execute(
                "DELETE FROM messages WHERE id = ? AND conversation_id = ?"
                " AND user_id = ?",
                (message_id, conversation_id, user_id),
            )
            if cursor.rowcount:
                self._conn.execute(
                    "UPDATE conversations SET updated_at = ?,"
                    " message_count = MAX(message_count - 1, 0) WHERE id = ?",
                    (utcnow_iso(), conversation_id),
                )
            return cursor.rowcount > 0
    def upsert_memory(self, user_id: str, key: str, value: str, kind: str = "fact") -> dict:
        key = _clean_text(key, "key", maximum=200)
        value = _clean_text(value, "value", maximum=_MAX_MEMORY_VALUE)
        kind = _clean_text(kind, "kind", maximum=64)
        now = utcnow_iso()
        try:
            with self.transaction():
                self._conn.execute(
                    "INSERT INTO memories(id, user_id, key, value, kind,"
                    " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(user_id, key) DO UPDATE SET value = excluded.value,"
                    " kind = excluded.kind, updated_at = excluded.updated_at",
                    (_new_id(), user_id, key, value, kind, now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise NotFoundError("user not found") from exc
        return self.get_memory(user_id, key)  # type: ignore[return-value]
    def get_memory(self, user_id: str, key: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE user_id = ? AND key = ?", (user_id, key),).fetchone()
            return dict(row) if row else None
    def list_memories(self, user_id: str, *, limit: Any = 100, offset: Any = 0) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE user_id = ?"
                " ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (user_id, _clamp_limit(limit, 100, 500), _clamp_offset(offset)),
            ).fetchall()
            return [dict(row) for row in rows]
    def delete_memory(self, user_id: str, key: str) -> bool:
        with self.transaction():
            cursor = self._conn.execute("DELETE FROM memories WHERE user_id = ? AND key = ?", (user_id, key))
            return cursor.rowcount > 0
    def create_approval(
        self,
        user_id: str,
        action: str,
        *,
        payload: Optional[dict] = None,
        conversation_id: Optional[str] = None,
        ttl_seconds: Optional[int] = 3600,
    ) -> dict:
        action = _clean_text(action, "action", maximum=200)
        payload_json = _dump_json(payload, "payload")
        now = utcnow()
        expires = (_iso(now + timedelta(seconds=ttl_seconds)) if ttl_seconds is not None else None)
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValidationError("ttl_seconds must be positive")
        approval_id = _new_id()
        with self.transaction():
            if conversation_id is not None:
                self.require_conversation(user_id, conversation_id)
            try:
                self._conn.execute(
                    "INSERT INTO approvals(id, user_id, conversation_id, action,"
                    " payload_json, status, created_at, expires_at)"
                    " VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)",
                    (approval_id, user_id, conversation_id, action,
                    payload_json, _iso(now), expires),
                )
            except sqlite3.IntegrityError as exc:
                raise NotFoundError("user not found") from exc
        return self.get_approval(user_id, approval_id)  # type: ignore[return-value]
    def get_approval(self, user_id: str, approval_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM approvals WHERE id = ? AND user_id = ?", (approval_id, user_id),).fetchone()
            return self._approval(row) if row else None
    def list_approvals(self, user_id: str, *, status: Optional[str] = None, limit: Any = 50, offset: Any = 0,) -> list[dict]:
        if status is not None and status not in _APPROVAL_STATUSES:
            raise ValidationError("status is not a valid approval status")
        clause = " AND status = ?" if status else ""
        params: list[Any] = [user_id]
        if status:
            params.append(status)
        params += [_clamp_limit(limit), _clamp_offset(offset)]
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM approvals WHERE user_id = ?{clause}"
                " ORDER BY created_at DESC LIMIT ? OFFSET ?",
                params,
            ).fetchall()
            return [self._approval(row) for row in rows]
    def decide_approval(self, user_id: str, approval_id: str, decision: str) -> dict:
        if decision not in ("approved", "rejected"):
            raise ValidationError("decision must be 'approved' or 'rejected'")
        now = utcnow_iso()
        expired = False
        with self.transaction():
            row = self._conn.execute("SELECT * FROM approvals WHERE id = ? AND user_id = ?", (approval_id, user_id),).fetchone()
            if row is None:
                raise NotFoundError("approval not found")
            if row["status"] != "pending":
                raise ConflictError(f"approval is already {row['status']}")
            if row["expires_at"] and row["expires_at"] <= now:
                # Persist the expiry (commit), then report the conflict below;
                # raising here would roll the UPDATE back.
                expired = True
                self._conn.execute("UPDATE approvals SET status = 'expired', decided_at = ?" " WHERE id = ?", (now, approval_id),)
            else:
                self._conn.execute("UPDATE approvals SET status = ?, decided_at = ? WHERE id = ?", (decision, now, approval_id),)
        if expired:
            raise ConflictError("approval has expired")
        return self.get_approval(user_id, approval_id)  # type: ignore[return-value]
    def log_audit(
        self,
        action: str,
        *,
        user_id: Optional[str] = None,
        resource_type: str = "",
        resource_id: str = "",
        details: Optional[dict] = None,
        ip_address: str = "",
    ) -> dict:
        action = _clean_text(action, "action", maximum=200)
        details_json = _dump_json(details, "details")
        with self.transaction():
            cursor = self._conn.execute(
                "INSERT INTO audit(user_id, action, resource_type, resource_id,"
                " details_json, ip_address, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (user_id, action, str(resource_type)[:100], str(resource_id)[:200],
                details_json, str(ip_address)[:64], utcnow_iso()),
            )
            audit_id = cursor.lastrowid
        with self._lock:
            row = self._conn.execute("SELECT * FROM audit WHERE id = ?", (audit_id,)).fetchone()
            return self._audit(row)
    def list_audit(self, user_id: str, *, limit: Any = 50, offset: Any = 0) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit WHERE user_id = ?"
                " ORDER BY id DESC LIMIT ? OFFSET ?",
                (user_id, _clamp_limit(limit), _clamp_offset(offset)),
            ).fetchall()
            return [self._audit(row) for row in rows]
