"""Approval system for a native AI assistant (Python 3.11+, stdlib only).

Every sensitive action must be approved before it runs.  The flow is:

1. The assistant calls :meth:`ApprovalManager.request_approval` describing
   exactly what it wants to do.  It gets back an :class:`ApprovalCard`
   showing the action, the target, the effect, and what will *not* happen.
2. The user approves or denies the card (``approve`` / ``deny``).
3. Immediately before executing, the assistant calls ``consume`` with the
   action it is about to perform.  Consumption succeeds only if the action
   fingerprint matches the approved one *exactly* -- changing any argument,
   the target, or the user invalidates the approval -- and it succeeds only
   once.  A consumed, denied, or expired approval can never be reused.

Users may also grant narrow, revocable "always allow" rules
(:class:`AllowRule`): an exact action on an exact target with exact
arguments, optionally capped by uses and/or an expiry.  Wildcards are
rejected, and critical-risk actions are never auto-approved by a rule.

Everything is isolated per user: one user cannot see, decide, consume, or
revoke another user's cards or rules (foreign ids look like missing ids).
Every transition is appended to a hash-chained audit log so tampering with
history is detectable via :meth:`ApprovalManager.verify_audit_chain`.

The manager is in-memory and thread-safe; ``to_dict`` / ``from_dict``
provide JSON-serialisable persistence for the embedding application.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Mapping, Optional, Sequence

__all__ = [
    "AllowRule",
    "ApprovalCard",
    "ApprovalError",
    "ApprovalExpired",
    "ApprovalManager",
    "ApprovalNotFound",
    "ApprovalStatus",
    "AuditEntry",
    "AlreadyConsumed",
    "AlreadyDecided",
    "ConsumptionReceipt",
    "FingerprintMismatch",
    "InvalidState",
    "RiskLevel",
    "RuleNotFound",
    "SensitiveAction",
    "ValidationError",
    "action_fingerprint",
    "canonical_encode",
]

_FINGERPRINT_VERSION = 1
_GENESIS_HASH = "0" * 64
_MAX_TEXT = 2_000
_MAX_WILL_NOT = 20
_MIN_TTL = 1.0
_MAX_TTL = 7 * 24 * 3600.0
_BROAD_TARGETS = {"*", "/", "all", "any", "**", "~", "."}


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

class ApprovalError(Exception):
    """Base class for every error raised by this module."""


class ValidationError(ApprovalError, ValueError):
    """The caller supplied an invalid request, rule, or argument value."""


class ApprovalNotFound(ApprovalError, LookupError):
    """No such approval for this user (foreign ids are reported this way)."""


class RuleNotFound(ApprovalError, LookupError):
    """No such allow-rule for this user."""


class InvalidState(ApprovalError):
    """The approval is not in a state that permits this operation."""


class AlreadyDecided(InvalidState):
    """The approval was already approved or denied."""


class AlreadyConsumed(InvalidState):
    """The approval was already used; approvals are strictly one-time."""


class ApprovalExpired(InvalidState):
    """The approval passed its expiry time before being used."""


class FingerprintMismatch(ApprovalError):
    """The action presented for consumption differs from the approved one."""


# --------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------

class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    CONSUMED = "consumed"

    @property
    def is_terminal(self) -> bool:
        return self in (ApprovalStatus.DENIED, ApprovalStatus.EXPIRED,
                        ApprovalStatus.CONSUMED)


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _RISK_RANK[self]

    @classmethod
    def coerce(cls, value: "RiskLevel | str") -> "RiskLevel":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            raise ValidationError(f"unknown risk level: {value!r}") from None


_RISK_RANK = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1,
              RiskLevel.HIGH: 2, RiskLevel.CRITICAL: 3}


# --------------------------------------------------------------------------
# Canonical encoding + fingerprinting
# --------------------------------------------------------------------------

def canonical_encode(value: Any) -> Any:
    """Encode *value* into a JSON-safe, type-tagged, deterministic form.

    Types are tagged so that ``1``, ``"1"``, ``True`` and ``1.0`` all encode
    differently: changing an argument's type must change the fingerprint.
    Unsupported values (arbitrary objects, NaN/infinity, non-string dict
    keys) raise :class:`ValidationError` rather than being silently coerced.
    """
    if value is None:
        return ["null"]
    if isinstance(value, bool):  # before int: bool is a subclass of int
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError("non-finite floats cannot be fingerprinted")
        return ["float", repr(value + 0.0)]  # normalises -0.0 to 0.0
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, (bytes, bytearray)):
        return ["bytes", bytes(value).hex()]
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValidationError("naive datetimes cannot be fingerprinted")
        return ["datetime", value.astimezone(timezone.utc).isoformat()]
    if isinstance(value, (list, tuple)):
        tag = "list" if isinstance(value, list) else "tuple"
        return [tag, [canonical_encode(item) for item in value]]
    if isinstance(value, (set, frozenset)):
        encoded = [canonical_encode(item) for item in value]
        encoded.sort(key=lambda item: json.dumps(item, sort_keys=True))
        return ["set" if isinstance(value, set) else "frozenset", encoded]
    if isinstance(value, Mapping):
        items = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValidationError(
                    f"argument keys must be strings, got {type(key).__name__}")
            items.append([key, canonical_encode(item)])
        items.sort(key=lambda pair: pair[0])
        return ["dict", items]
    raise ValidationError(
        f"value of type {type(value).__name__} cannot be fingerprinted")


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def action_fingerprint(user_id: str, action: str, target: str,
                       arguments: Optional[Mapping[str, Any]] = None) -> str:
    """Return the exact fingerprint binding user + action + target + args."""
    payload = {
        "v": _FINGERPRINT_VERSION,
        "user_id": user_id,
        "action": action,
        "target": target,
        "arguments": canonical_encode(dict(arguments or {})),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _require_text(name: str, value: Any, *, max_len: int = _MAX_TEXT) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    cleaned = value.strip()
    if len(cleaned) > max_len:
        raise ValidationError(f"{name} exceeds {max_len} characters")
    return cleaned


def _require_user(user_id: Any) -> str:
    return _require_text("user_id", user_id, max_len=200)


def _clean_arguments(arguments: Optional[Mapping[str, Any]]) -> dict:
    if arguments is None:
        return {}
    if not isinstance(arguments, Mapping):
        raise ValidationError("arguments must be a mapping of str to value")
    cleaned = {}
    for key, value in arguments.items():
        if not isinstance(key, str) or not key:
            raise ValidationError("argument names must be non-empty strings")
        cleaned[key] = copy.deepcopy(value)
    canonical_encode(cleaned)  # fail early on unfingerprintable values
    return cleaned


def _clean_will_not(will_not_happen: Sequence[str]) -> tuple:
    if isinstance(will_not_happen, str) or not will_not_happen:
        raise ValidationError(
            "will_not_happen must list at least one thing that will not happen")
    items = tuple(_require_text("will_not_happen item", item)
                  for item in will_not_happen)
    if len(items) > _MAX_WILL_NOT:
        raise ValidationError(f"will_not_happen allows at most {_MAX_WILL_NOT} items")
    if len(set(items)) != len(items):
        raise ValidationError("will_not_happen items must be unique")
    return items


def _clean_ttl(ttl_seconds: Optional[float], default: float) -> float:
    ttl = default if ttl_seconds is None else float(ttl_seconds)
    if not math.isfinite(ttl) or not (_MIN_TTL <= ttl <= _MAX_TTL):
        raise ValidationError(
            f"ttl_seconds must be between {_MIN_TTL:g} and {_MAX_TTL:g}")
    return ttl


def _iso(epoch: Optional[float]) -> Optional[str]:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SensitiveAction:
    """A precise description of one sensitive action awaiting approval."""

    user_id: str
    action: str
    target: str
    effect: str
    will_not_happen: tuple
    arguments: Mapping[str, Any] = field(default_factory=dict)
    risk: RiskLevel = RiskLevel.MEDIUM
    reversible: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "user_id", _require_user(self.user_id))
        object.__setattr__(self, "action", _require_text("action", self.action))
        object.__setattr__(self, "target", _require_text("target", self.target))
        object.__setattr__(self, "effect", _require_text("effect", self.effect))
        object.__setattr__(self, "will_not_happen",
                           _clean_will_not(self.will_not_happen))
        object.__setattr__(self, "arguments", _clean_arguments(self.arguments))
        object.__setattr__(self, "risk", RiskLevel.coerce(self.risk))
        if not isinstance(self.reversible, bool):
            raise ValidationError("reversible must be a bool")

    @property
    def fingerprint(self) -> str:
        return action_fingerprint(self.user_id, self.action, self.target,
                                  self.arguments)


@dataclass
class ApprovalCard:
    """The card shown to the user, plus its lifecycle state."""

    approval_id: str
    user_id: str
    action: str
    target: str
    effect: str
    will_not_happen: tuple
    arguments: dict
    risk: RiskLevel
    reversible: bool
    fingerprint: str
    status: ApprovalStatus
    created_at: float
    expires_at: float
    decided_at: Optional[float] = None
    decision_reason: Optional[str] = None
    consumed_at: Optional[float] = None
    auto_rule_id: Optional[str] = None

    def is_expired_at(self, now: float) -> bool:
        return (self.status in (ApprovalStatus.PENDING, ApprovalStatus.APPROVED)
                and now >= self.expires_at)

    def seconds_left(self, now: float) -> float:
        return max(0.0, self.expires_at - now)

    def render_text(self) -> str:
        """Human-readable card: action, target, effect, what will not happen."""
        lines = [
            "بطاقة موافقة",
            f"الإجراء: {self.action}",
            f"الهدف: {self.target}",
            f"الأثر: {self.effect}",
            "لن يحدث:",
        ]
        lines.extend(f"  - {item}" for item in self.will_not_happen)
        if self.arguments:
            shown = ", ".join(f"{k}={v!r}" for k, v in
                              sorted(self.arguments.items()))
            lines.append(f"الوسائط: {shown}")
        lines.append(f"الخطورة: {self.risk.value}")
        lines.append(f"قابل للتراجع: {'نعم' if self.reversible else 'لا'}")
        lines.append(f"الحالة: {self.status.value}")
        lines.append(f"تنتهي في: {_iso(self.expires_at)}")
        lines.append(f"بصمة الإجراء: {self.fingerprint[:16]}…")
        if self.auto_rule_id:
            lines.append(f"وُوفق تلقائيًا بقاعدة سماح: {self.auto_rule_id}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "approval_id": self.approval_id,
            "user_id": self.user_id,
            "action": self.action,
            "target": self.target,
            "effect": self.effect,
            "will_not_happen": list(self.will_not_happen),
            "arguments": copy.deepcopy(self.arguments),
            "risk": self.risk.value,
            "reversible": self.reversible,
            "fingerprint": self.fingerprint,
            "status": self.status.value,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "decided_at": self.decided_at,
            "decision_reason": self.decision_reason,
            "consumed_at": self.consumed_at,
            "auto_rule_id": self.auto_rule_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ApprovalCard":
        card = cls(
            approval_id=data["approval_id"], user_id=data["user_id"],
            action=data["action"], target=data["target"],
            effect=data["effect"],
            will_not_happen=tuple(data["will_not_happen"]),
            arguments=_clean_arguments(data.get("arguments")),
            risk=RiskLevel.coerce(data["risk"]),
            reversible=bool(data["reversible"]),
            fingerprint=data["fingerprint"],
            status=ApprovalStatus(data["status"]),
            created_at=float(data["created_at"]),
            expires_at=float(data["expires_at"]),
            decided_at=data.get("decided_at"),
            decision_reason=data.get("decision_reason"),
            consumed_at=data.get("consumed_at"),
            auto_rule_id=data.get("auto_rule_id"),
        )
        expected = action_fingerprint(card.user_id, card.action, card.target,
                                      card.arguments)
        if not secrets.compare_digest(expected, card.fingerprint):
            raise ValidationError(
                f"stored fingerprint does not match card {card.approval_id}")
        return card


@dataclass
class AllowRule:
    """A narrow, revocable standing permission.

    Matches only the exact action, exact target, and exact arguments it was
    created with, only for its owner, only up to ``max_risk``, and only
    until revoked, expired, or exhausted (``max_uses``).
    """

    rule_id: str
    user_id: str
    action: str
    target: str
    arguments: dict
    max_risk: RiskLevel
    created_at: float
    expires_at: Optional[float] = None
    max_uses: Optional[int] = None
    uses: int = 0
    revoked_at: Optional[float] = None
    note: Optional[str] = None

    @property
    def revoked(self) -> bool:
        return self.revoked_at is not None

    def is_active_at(self, now: float) -> bool:
        if self.revoked:
            return False
        if self.expires_at is not None and now >= self.expires_at:
            return False
        if self.max_uses is not None and self.uses >= self.max_uses:
            return False
        return True

    def matches(self, action: SensitiveAction, now: float) -> bool:
        if not self.is_active_at(now):
            return False
        if action.user_id != self.user_id:
            return False
        if action.risk.rank > self.max_risk.rank:
            return False
        if action.risk is RiskLevel.CRITICAL:
            return False  # critical actions always need a human decision
        return secrets.compare_digest(
            action_fingerprint(self.user_id, self.action, self.target,
                               self.arguments),
            action.fingerprint)

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id, "user_id": self.user_id,
            "action": self.action, "target": self.target,
            "arguments": copy.deepcopy(self.arguments),
            "max_risk": self.max_risk.value,
            "created_at": self.created_at, "expires_at": self.expires_at,
            "max_uses": self.max_uses, "uses": self.uses,
            "revoked_at": self.revoked_at, "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AllowRule":
        return cls(
            rule_id=data["rule_id"], user_id=data["user_id"],
            action=data["action"], target=data["target"],
            arguments=_clean_arguments(data.get("arguments")),
            max_risk=RiskLevel.coerce(data["max_risk"]),
            created_at=float(data["created_at"]),
            expires_at=data.get("expires_at"),
            max_uses=data.get("max_uses"), uses=int(data.get("uses", 0)),
            revoked_at=data.get("revoked_at"), note=data.get("note"),
        )


@dataclass(frozen=True)
class ConsumptionReceipt:
    """Proof that an approval was consumed exactly once, for this action."""

    approval_id: str
    user_id: str
    action: str
    target: str
    fingerprint: str
    consumed_at: float
    auto_rule_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "approval_id": self.approval_id, "user_id": self.user_id,
            "action": self.action, "target": self.target,
            "fingerprint": self.fingerprint,
            "consumed_at": self.consumed_at,
            "consumed_at_iso": _iso(self.consumed_at),
            "auto_rule_id": self.auto_rule_id,
        }


@dataclass(frozen=True)
class AuditEntry:
    """One link in the hash-chained audit log."""

    seq: int
    timestamp: float
    event: str
    user_id: str
    approval_id: Optional[str]
    rule_id: Optional[str]
    details: Mapping[str, Any]
    prev_hash: str
    entry_hash: str

    def compute_hash(self) -> str:
        payload = {
            "seq": self.seq, "timestamp": self.timestamp,
            "event": self.event, "user_id": self.user_id,
            "approval_id": self.approval_id, "rule_id": self.rule_id,
            "details": canonical_encode(dict(self.details)),
            "prev_hash": self.prev_hash,
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {
            "seq": self.seq, "timestamp": self.timestamp,
            "timestamp_iso": _iso(self.timestamp), "event": self.event,
            "user_id": self.user_id, "approval_id": self.approval_id,
            "rule_id": self.rule_id, "details": dict(self.details),
            "prev_hash": self.prev_hash, "entry_hash": self.entry_hash,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AuditEntry":
        return cls(
            seq=int(data["seq"]), timestamp=float(data["timestamp"]),
            event=data["event"], user_id=data["user_id"],
            approval_id=data.get("approval_id"),
            rule_id=data.get("rule_id"),
            details=dict(data.get("details") or {}),
            prev_hash=data["prev_hash"], entry_hash=data["entry_hash"],
        )


# --------------------------------------------------------------------------
# Manager
# --------------------------------------------------------------------------

class ApprovalManager:
    """Owns approval cards, allow-rules, and the audit chain.

    ``clock`` returns epoch seconds; inject a fake in tests.  All public
    methods are thread-safe.  Returned cards/rules are copies, so callers
    cannot mutate internal state (or another user's state) through them.
    """

    def __init__(self, *, clock: Optional[Callable[[], float]] = None,
                 default_ttl_seconds: float = 300.0) -> None:
        self._clock = clock or time.time
        self._default_ttl = _clean_ttl(default_ttl_seconds, 300.0)
        self._lock = threading.RLock()
        self._cards: dict = {}
        self._rules: dict = {}
        self._audit: list = []

    # -- internals ---------------------------------------------------------

    def _now(self) -> float:
        return float(self._clock())

    def _audit_append(self, event: str, user_id: str,
                      approval_id: Optional[str] = None,
                      rule_id: Optional[str] = None,
                      details: Optional[Mapping[str, Any]] = None) -> AuditEntry:
        prev = self._audit[-1].entry_hash if self._audit else _GENESIS_HASH
        entry = AuditEntry(
            seq=len(self._audit) + 1, timestamp=self._now(), event=event,
            user_id=user_id, approval_id=approval_id, rule_id=rule_id,
            details=dict(details or {}), prev_hash=prev, entry_hash="")
        entry = AuditEntry(**{**entry.__dict__,
                              "entry_hash": entry.compute_hash()})
        self._audit.append(entry)
        return entry

    def _owned_card(self, user_id: str, approval_id: str) -> ApprovalCard:
        card = self._cards.get(approval_id)
        if card is None or card.user_id != user_id:
            raise ApprovalNotFound(f"no approval {approval_id!r} for this user")
        return card

    def _owned_rule(self, user_id: str, rule_id: str) -> AllowRule:
        rule = self._rules.get(rule_id)
        if rule is None or rule.user_id != user_id:
            raise RuleNotFound(f"no allow-rule {rule_id!r} for this user")
        return rule

    def _expire_if_due(self, card: ApprovalCard, now: float) -> bool:
        if card.is_expired_at(now):
            card.status = ApprovalStatus.EXPIRED
            self._audit_append("expired", card.user_id, card.approval_id,
                               details={"fingerprint": card.fingerprint})
            return True
        return False

    @staticmethod
    def _copy_card(card: ApprovalCard) -> ApprovalCard:
        return copy.deepcopy(card)

    @staticmethod
    def _copy_rule(rule: AllowRule) -> AllowRule:
        return copy.deepcopy(rule)

    # -- requesting --------------------------------------------------------

    def request_approval(self, action: SensitiveAction, *,
                         ttl_seconds: Optional[float] = None) -> ApprovalCard:
        """Create a pending card, or an auto-approved one if a rule matches.

        Auto-approval still creates a one-time card bound to the exact
        fingerprint; the rule only replaces the human click, nothing else.
        """
        if not isinstance(action, SensitiveAction):
            raise ValidationError("action must be a SensitiveAction")
        ttl = _clean_ttl(ttl_seconds, self._default_ttl)
        with self._lock:
            now = self._now()
            card = ApprovalCard(
                approval_id=_new_id("apr"), user_id=action.user_id,
                action=action.action, target=action.target,
                effect=action.effect, will_not_happen=action.will_not_happen,
                arguments=copy.deepcopy(dict(action.arguments)),
                risk=action.risk, reversible=action.reversible,
                fingerprint=action.fingerprint,
                status=ApprovalStatus.PENDING,
                created_at=now, expires_at=now + ttl)
            self._cards[card.approval_id] = card
            self._audit_append(
                "requested", card.user_id, card.approval_id,
                details={"action": card.action, "target": card.target,
                         "risk": card.risk.value,
                         "fingerprint": card.fingerprint,
                         "expires_at": card.expires_at})
            rule = self._matching_rule(action, now)
            if rule is not None:
                rule.uses += 1
                card.status = ApprovalStatus.APPROVED
                card.decided_at = now
                card.auto_rule_id = rule.rule_id
                card.decision_reason = "auto-approved by allow-rule"
                self._audit_append(
                    "auto_approved", card.user_id, card.approval_id,
                    rule_id=rule.rule_id,
                    details={"fingerprint": card.fingerprint,
                             "rule_uses": rule.uses})
                if not rule.is_active_at(now):
                    self._audit_append(
                        "rule_exhausted", card.user_id, card.approval_id,
                        rule_id=rule.rule_id,
                        details={"uses": rule.uses,
                                 "max_uses": rule.max_uses})
            return self._copy_card(card)

    def request(self, user_id: str, action: str, target: str, effect: str,
                will_not_happen: Sequence[str], *,
                arguments: Optional[Mapping[str, Any]] = None,
                risk: "RiskLevel | str" = RiskLevel.MEDIUM,
                reversible: bool = False,
                ttl_seconds: Optional[float] = None) -> ApprovalCard:
        """Convenience wrapper building a :class:`SensitiveAction` inline."""
        return self.request_approval(
            SensitiveAction(user_id=user_id, action=action, target=target,
                            effect=effect, will_not_happen=tuple(will_not_happen),
                            arguments=arguments or {}, risk=RiskLevel.coerce(risk),
                            reversible=reversible),
            ttl_seconds=ttl_seconds)

    def _matching_rule(self, action: SensitiveAction,
                       now: float) -> Optional[AllowRule]:
        for rule in self._rules.values():
            if rule.matches(action, now):
                return rule
        return None

    # -- reading -----------------------------------------------------------

    def get_card(self, user_id: str, approval_id: str) -> ApprovalCard:
        user_id = _require_user(user_id)
        with self._lock:
            card = self._owned_card(user_id, approval_id)
            self._expire_if_due(card, self._now())
            return self._copy_card(card)

    def list_cards(self, user_id: str,
                   status: Optional[ApprovalStatus] = None) -> list:
        user_id = _require_user(user_id)
        with self._lock:
            now = self._now()
            cards = [c for c in self._cards.values() if c.user_id == user_id]
            for card in cards:
                self._expire_if_due(card, now)
            if status is not None:
                cards = [c for c in cards if c.status is status]
            cards.sort(key=lambda c: (c.created_at, c.approval_id))
            return [self._copy_card(c) for c in cards]

    def list_pending(self, user_id: str) -> list:
        return self.list_cards(user_id, ApprovalStatus.PENDING)

    # -- deciding ----------------------------------------------------------

    def approve(self, user_id: str, approval_id: str, *,
                reason: Optional[str] = None) -> ApprovalCard:
        return self._decide(user_id, approval_id, approve=True, reason=reason)

    def deny(self, user_id: str, approval_id: str, *,
             reason: Optional[str] = None) -> ApprovalCard:
        return self._decide(user_id, approval_id, approve=False, reason=reason)

    def _decide(self, user_id: str, approval_id: str, *, approve: bool,
                reason: Optional[str]) -> ApprovalCard:
        user_id = _require_user(user_id)
        if reason is not None:
            reason = _require_text("reason", reason)
        with self._lock:
            card = self._owned_card(user_id, approval_id)
            now = self._now()
            if self._expire_if_due(card, now) \
                    or card.status is ApprovalStatus.EXPIRED:
                raise ApprovalExpired(f"approval {approval_id} has expired")
            if card.status is ApprovalStatus.CONSUMED:
                raise AlreadyConsumed(f"approval {approval_id} was already used")
            if card.status is not ApprovalStatus.PENDING:
                raise AlreadyDecided(
                    f"approval {approval_id} is already {card.status.value}")
            card.status = (ApprovalStatus.APPROVED if approve
                           else ApprovalStatus.DENIED)
            card.decided_at = now
            card.decision_reason = reason
            self._audit_append(
                "approved" if approve else "denied", user_id, approval_id,
                details={"fingerprint": card.fingerprint, "reason": reason})
            return self._copy_card(card)

    def revoke_approval(self, user_id: str, approval_id: str, *,
                        reason: Optional[str] = None) -> ApprovalCard:
        """Withdraw a pending or approved (unused) approval -> denied."""
        user_id = _require_user(user_id)
        if reason is not None:
            reason = _require_text("reason", reason)
        with self._lock:
            card = self._owned_card(user_id, approval_id)
            now = self._now()
            if self._expire_if_due(card, now) \
                    or card.status is ApprovalStatus.EXPIRED:
                raise ApprovalExpired(f"approval {approval_id} has expired")
            if card.status is ApprovalStatus.CONSUMED:
                raise AlreadyConsumed(f"approval {approval_id} was already used")
            if card.status is ApprovalStatus.DENIED:
                raise AlreadyDecided(f"approval {approval_id} is already denied")
            card.status = ApprovalStatus.DENIED
            card.decided_at = now
            card.decision_reason = reason or "revoked by user"
            self._audit_append(
                "revoked", user_id, approval_id,
                details={"fingerprint": card.fingerprint,
                         "reason": card.decision_reason})
            return self._copy_card(card)

    # -- consuming (the actual gate) ---------------------------------------

    def consume(self, user_id: str, approval_id: str, action: str,
                target: str,
                arguments: Optional[Mapping[str, Any]] = None
                ) -> ConsumptionReceipt:
        """Spend an approved card on exactly the approved action, once.

        Raises :class:`FingerprintMismatch` (without spending the card) if
        the presented action/target/arguments differ in any way, so a
        mistaken attempt cannot burn a legitimate approval -- but it is
        written to the audit log.
        """
        user_id = _require_user(user_id)
        action = _require_text("action", action)
        target = _require_text("target", target)
        cleaned = _clean_arguments(arguments)
        presented = action_fingerprint(user_id, action, target, cleaned)
        with self._lock:
            card = self._owned_card(user_id, approval_id)
            now = self._now()
            if card.status is ApprovalStatus.CONSUMED:
                self._reject_consume(card, "already_consumed", presented)
                raise AlreadyConsumed(
                    f"approval {approval_id} was already used; "
                    "request a new one")
            if self._expire_if_due(card, now):
                raise ApprovalExpired(f"approval {approval_id} has expired")
            if card.status is ApprovalStatus.DENIED:
                self._reject_consume(card, "denied", presented)
                raise InvalidState(f"approval {approval_id} was denied")
            if card.status is ApprovalStatus.EXPIRED:
                raise ApprovalExpired(f"approval {approval_id} has expired")
            if card.status is ApprovalStatus.PENDING:
                self._reject_consume(card, "pending", presented)
                raise InvalidState(
                    f"approval {approval_id} is still pending a decision")
            if not secrets.compare_digest(presented, card.fingerprint):
                self._reject_consume(card, "fingerprint_mismatch", presented)
                raise FingerprintMismatch(
                    "the action presented differs from the approved action; "
                    "any change to action, target, or arguments requires a "
                    "new approval")
            card.status = ApprovalStatus.CONSUMED
            card.consumed_at = now
            self._audit_append(
                "consumed", user_id, approval_id, rule_id=card.auto_rule_id,
                details={"action": card.action, "target": card.target,
                         "fingerprint": card.fingerprint})
            return ConsumptionReceipt(
                approval_id=card.approval_id, user_id=user_id,
                action=card.action, target=card.target,
                fingerprint=card.fingerprint, consumed_at=now,
                auto_rule_id=card.auto_rule_id)

    def _reject_consume(self, card: ApprovalCard, why: str,
                        presented: str) -> None:
        self._audit_append(
            "consume_rejected", card.user_id, card.approval_id,
            details={"why": why, "status": card.status.value,
                     "approved_fingerprint": card.fingerprint,
                     "presented_fingerprint": presented})

    def consume_action(self, approval_id: str,
                       action: SensitiveAction) -> ConsumptionReceipt:
        """Consume using a :class:`SensitiveAction` (user taken from it)."""
        return self.consume(action.user_id, approval_id, action.action,
                            action.target, dict(action.arguments))

    def execute_guarded(self, user_id: str, approval_id: str, action: str,
                        target: str,
                        arguments: Optional[Mapping[str, Any]],
                        fn: Callable[[], Any]) -> Any:
        """Consume the approval, then run ``fn`` exactly once.

        The approval is spent *before* ``fn`` runs: if ``fn`` raises, the
        approval stays consumed, so a retry needs a fresh approval rather
        than silently re-running a half-completed sensitive action.
        """
        if not callable(fn):
            raise ValidationError("fn must be callable")
        self.consume(user_id, approval_id, action, target, arguments)
        return fn()

    # -- expiry sweep ------------------------------------------------------

    def expire_sweep(self) -> list:
        """Expire every due card (all users); return the expired ids."""
        with self._lock:
            now = self._now()
            return [card.approval_id for card in self._cards.values()
                    if self._expire_if_due(card, now)]

    # -- allow-rules -------------------------------------------------------

    def create_allow_rule(self, user_id: str, action: str, target: str, *,
                          arguments: Optional[Mapping[str, Any]] = None,
                          max_risk: "RiskLevel | str" = RiskLevel.MEDIUM,
                          ttl_seconds: Optional[float] = None,
                          max_uses: Optional[int] = None,
                          note: Optional[str] = None) -> AllowRule:
        """Create a narrow standing permission.  Wildcards are rejected.

        The rule covers only this exact action + target + arguments for
        this user, at or below ``max_risk`` (never critical), until it is
        revoked, its TTL passes, or ``max_uses`` auto-approvals are spent.
        """
        user_id = _require_user(user_id)
        action = _require_text("action", action)
        target = _require_text("target", target)
        for label, value in (("action", action), ("target", target)):
            if any(ch in value for ch in "*?[]"):
                raise ValidationError(
                    f"allow-rule {label} must be exact; wildcards are not allowed")
        if target.lower() in _BROAD_TARGETS:
            raise ValidationError(f"allow-rule target {target!r} is too broad")
        risk = RiskLevel.coerce(max_risk)
        if risk is RiskLevel.CRITICAL:
            raise ValidationError(
                "allow-rules cannot cover critical-risk actions")
        if max_uses is not None:
            if isinstance(max_uses, bool) or not isinstance(max_uses, int) \
                    or max_uses < 1:
                raise ValidationError("max_uses must be a positive int or None")
        if note is not None:
            note = _require_text("note", note)
        cleaned = _clean_arguments(arguments)
        with self._lock:
            now = self._now()
            expires_at = None
            if ttl_seconds is not None:
                expires_at = now + _clean_ttl(ttl_seconds, self._default_ttl)
            for existing in self._rules.values():
                if (existing.user_id == user_id
                        and existing.is_active_at(now)
                        and existing.action == action
                        and existing.target == target
                        and canonical_encode(existing.arguments)
                        == canonical_encode(cleaned)):
                    raise ValidationError(
                        "an identical active allow-rule already exists: "
                        f"{existing.rule_id}")
            rule = AllowRule(
                rule_id=_new_id("rule"), user_id=user_id, action=action,
                target=target, arguments=cleaned, max_risk=risk,
                created_at=now, expires_at=expires_at, max_uses=max_uses,
                note=note)
            self._rules[rule.rule_id] = rule
            self._audit_append(
                "rule_created", user_id, rule_id=rule.rule_id,
                details={"action": action, "target": target,
                         "max_risk": risk.value, "max_uses": max_uses,
                         "expires_at": expires_at,
                         "fingerprint": action_fingerprint(
                             user_id, action, target, cleaned)})
            return self._copy_rule(rule)

    def revoke_rule(self, user_id: str, rule_id: str) -> AllowRule:
        """Revoke a rule immediately; already-approved cards stay approved
        until they expire or are revoked individually (they were granted
        while the rule was active), but no new auto-approvals occur."""
        user_id = _require_user(user_id)
        with self._lock:
            rule = self._owned_rule(user_id, rule_id)
            if rule.revoked:
                raise InvalidState(f"allow-rule {rule_id} is already revoked")
            rule.revoked_at = self._now()
            self._audit_append(
                "rule_revoked", user_id, rule_id=rule_id,
                details={"action": rule.action, "target": rule.target,
                         "uses": rule.uses})
            return self._copy_rule(rule)

    def list_rules(self, user_id: str, *,
                   include_inactive: bool = False) -> list:
        user_id = _require_user(user_id)
        with self._lock:
            now = self._now()
            rules = [r for r in self._rules.values() if r.user_id == user_id]
            if not include_inactive:
                rules = [r for r in rules if r.is_active_at(now)]
            rules.sort(key=lambda r: (r.created_at, r.rule_id))
            return [self._copy_rule(r) for r in rules]

    def get_rule(self, user_id: str, rule_id: str) -> AllowRule:
        user_id = _require_user(user_id)
        with self._lock:
            return self._copy_rule(self._owned_rule(user_id, rule_id))

    # -- audit -------------------------------------------------------------

    def audit_log(self, user_id: Optional[str] = None) -> list:
        """Audit entries in order; pass ``user_id`` to see only theirs."""
        if user_id is not None:
            user_id = _require_user(user_id)
        with self._lock:
            entries = list(self._audit)
        if user_id is not None:
            entries = [e for e in entries if e.user_id == user_id]
        return entries

    def verify_audit_chain(self) -> bool:
        """Recompute every hash and link; False if history was tampered with."""
        with self._lock:
            entries = list(self._audit)
        prev = _GENESIS_HASH
        for expected_seq, entry in enumerate(entries, start=1):
            if entry.seq != expected_seq or entry.prev_hash != prev:
                return False
            if not secrets.compare_digest(entry.compute_hash(),
                                          entry.entry_hash):
                return False
            prev = entry.entry_hash
        return True

    def audit_head(self) -> str:
        """Hash of the latest entry (genesis hash when empty).

        Persisting this externally lets the embedding app detect truncation
        of the stored log, which internal verification alone cannot.
        """
        with self._lock:
            return self._audit[-1].entry_hash if self._audit else _GENESIS_HASH

    # -- stats / housekeeping ----------------------------------------------

    def stats(self, user_id: str) -> dict:
        user_id = _require_user(user_id)
        with self._lock:
            now = self._now()
            cards = [c for c in self._cards.values() if c.user_id == user_id]
            for card in cards:
                self._expire_if_due(card, now)
            by_status = {s.value: 0 for s in ApprovalStatus}
            for card in cards:
                by_status[card.status.value] += 1
            return {
                "user_id": user_id,
                "cards": by_status,
                "active_rules": sum(
                    1 for r in self._rules.values()
                    if r.user_id == user_id and r.is_active_at(now)),
                "audit_entries": sum(
                    1 for e in self._audit if e.user_id == user_id),
            }

    def purge_terminal(self, user_id: str, *, older_than_seconds: float) -> int:
        """Drop a user's terminal cards older than the given age.

        Audit entries are never purged.  Returns how many cards were removed.
        """
        user_id = _require_user(user_id)
        if older_than_seconds < 0:
            raise ValidationError("older_than_seconds must be >= 0")
        with self._lock:
            now = self._now()
            for card in self._cards.values():
                if card.user_id == user_id:
                    self._expire_if_due(card, now)
            cutoff = now - float(older_than_seconds)
            doomed = [cid for cid, c in self._cards.items()
                      if c.user_id == user_id and c.status.is_terminal
                      and c.created_at < cutoff]
            for cid in doomed:
                del self._cards[cid]
            if doomed:
                self._audit_append("purged", user_id,
                                   details={"cards_removed": len(doomed)})
            return len(doomed)

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "version": _FINGERPRINT_VERSION,
                "default_ttl_seconds": self._default_ttl,
                "cards": [c.to_dict() for c in self._cards.values()],
                "rules": [r.to_dict() for r in self._rules.values()],
                "audit": [e.to_dict() for e in self._audit],
                "audit_head": self.audit_head(),
            }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *,
                  clock: Optional[Callable[[], float]] = None
                  ) -> "ApprovalManager":
        """Restore a manager, verifying card fingerprints and the audit chain."""
        if int(data.get("version", 0)) != _FINGERPRINT_VERSION:
            raise ValidationError("unsupported approvals snapshot version")
        manager = cls(clock=clock,
                      default_ttl_seconds=float(
                          data.get("default_ttl_seconds", 300.0)))
        for raw in data.get("cards", []):
            card = ApprovalCard.from_dict(raw)
            if card.approval_id in manager._cards:
                raise ValidationError(f"duplicate approval id {card.approval_id}")
            manager._cards[card.approval_id] = card
        for raw in data.get("rules", []):
            rule = AllowRule.from_dict(raw)
            if rule.rule_id in manager._rules:
                raise ValidationError(f"duplicate rule id {rule.rule_id}")
            manager._rules[rule.rule_id] = rule
        manager._audit = [AuditEntry.from_dict(e) for e in data.get("audit", [])]
        if not manager.verify_audit_chain():
            raise ValidationError("audit chain verification failed on restore")
        head = data.get("audit_head")
        if head is not None and not secrets.compare_digest(
                head, manager.audit_head()):
            raise ValidationError("audit head mismatch on restore (truncated?)")
        return manager
