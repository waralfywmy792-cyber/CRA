"""Long-term memory for an original AI assistant (stdlib only, Python 3.11+).

The store keeps facts, preferences, people and projects per user with
strict isolation: every operation is scoped by ``user_id`` and one user's
memories are never visible to another, even by id.

Features
--------
* Rule-based extraction from Arabic/English messages ("اسمي ...",
  "أفضل ...", "ساكن في ...", "my name is ...", "I prefer ...") with a
  confidence score and a recorded source for every item.
* Weighted text search: term relevance (key/value hits count double,
  exact-phrase bonus, prefix matching) multiplied by importance,
  recency decay (30-day half-life) and confidence.
* Conflict handling: a new value for an existing ``(kind, key)`` slot
  supersedes the old one; the old version stays queryable as history.
  Re-stating the same value reinforces the existing item instead of
  duplicating it.
* Expiry via TTL / ``expires_at`` (lazy on read, plus ``purge_expired``).
* JSON export/import per user, optional JSON-file persistence for the
  whole store, and full per-user deletion.
* Secret hygiene: API keys, tokens, passwords, private keys, JWTs and
  card numbers are redacted before storage; a memory that is nothing
  but a secret is refused, and extraction skips secret-bearing text.

Public interface: ``MemoryStore.add / search / recall_for_context /
forget / export`` (plus the supporting methods documented below).
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

__all__ = [
    "MemoryKind",
    "MemoryStatus",
    "MemoryItem",
    "ExtractedMemory",
    "SearchResult",
    "MemoryStore",
    "extract_memories",
    "scrub_secrets",
    "contains_secret",
    "normalize_text",
    "tokenize",
]

EXPORT_VERSION = 1
REDACTED = "[REDACTED]"
_RECENCY_HALF_LIFE_DAYS = 30.0
_MAX_TEXT_LEN = 2000
_MAX_VALUE_LEN = 300


class MemoryKind(str, Enum):
    FACT = "fact"
    PREFERENCE = "preference"
    PERSON = "person"
    PROJECT = "project"
    NOTE = "note"


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"


# Default importance per kind; individual patterns/items may override.
_KIND_IMPORTANCE = {
    MemoryKind.FACT: 0.7,
    MemoryKind.PREFERENCE: 0.6,
    MemoryKind.PERSON: 0.8,
    MemoryKind.PROJECT: 0.8,
    MemoryKind.NOTE: 0.4,
}


# --------------------------------------------------------------------------
# Text normalization / tokenization (Arabic-aware)
# --------------------------------------------------------------------------

_AR_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_AR_FOLD = str.maketrans({
    "إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا",
    "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي",
})
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_STOPWORDS = frozenset(
    """
    the a an and or of to in on at for with is are was were be been i you he
    she we they my your his her our their me him them it this that as by from
    في من الي علي عن ان أن ما لا لم لن هو هي انا أنا نحن هم كان كانت يكون
    عند لدي لدى بين غير كل أي هذا هذه ذلك تلك الذي التي مع بعد قبل عندي
    """.split()
)


def normalize_text(text: str) -> str:
    """Fold Arabic letter variants/diacritics and case for matching."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _AR_DIACRITICS.sub("", text)
    text = text.translate(_AR_FOLD)
    return text.lower().strip()


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(normalize_text(text))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return tokens


def _norm_value(value: str) -> str:
    return " ".join(tokenize(value, drop_stopwords=False))


def _norm_key(key: str) -> str:
    return re.sub(r"\s+", "_", normalize_text(key).strip(" :_-"))


# --------------------------------------------------------------------------
# Secret scrubbing
# --------------------------------------------------------------------------

# (label, pattern). Order matters: specific shapes before generic ones.
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        re.DOTALL)),
    ("api_key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE)),
    ("card_number", re.compile(r"\b(?:\d{4}[ -]){3}\d{4}\b")),
    ("credential_assignment", re.compile(
        r"\b(?:password|passwd|pwd|api[_-]?key|secret|access[_-]?token|"
        r"auth[_-]?token|private[_-]?key)\s*[:=]\s*\S+",
        re.IGNORECASE)),
    ("credential_arabic", re.compile(
        r"(?:كلمة\s*(?:السر|المرور)|الباسورد|الباسوورد|المفتاح\s*السري|"
        r"رقم\s*السر|الرمز\s*السري)\s*(?:هي|هو|:|=)?\s*\S+")),
    # Standalone very long mixed alphanumeric token: almost surely a key.
    ("long_token", re.compile(r"\b(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])"
                              r"[A-Za-z0-9_-]{48,}\b")),
]


def scrub_secrets(text: str) -> tuple[str, list[str]]:
    """Return ``(clean_text, labels_of_what_was_redacted)``."""
    found: list[str] = []
    clean = text or ""
    for label, pattern in _SECRET_PATTERNS:
        clean, n = pattern.subn(REDACTED, clean)
        if n:
            found.extend([label] * n)
    return clean, found


def contains_secret(text: str) -> bool:
    return any(p.search(text or "") for _, p in _SECRET_PATTERNS)


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class MemoryItem:
    id: str
    user_id: str
    kind: MemoryKind
    key: str                      # slot identity, e.g. "name", "city"
    text: str                     # human-readable statement
    value: str = ""               # the salient value, e.g. the city name
    confidence: float = 0.9       # 0..1, how sure we are it is true
    importance: float = 0.6       # 0..1, how much it matters for recall
    source: str = "explicit"      # "explicit" | "message" | "import" | ...
    status: MemoryStatus = MemoryStatus.ACTIVE
    created_at: float = 0.0
    updated_at: float = 0.0
    expires_at: Optional[float] = None
    supersedes: Optional[str] = None       # id of the version this replaced
    superseded_by: Optional[str] = None    # id of the version that replaced it
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    access_count: int = 0
    last_accessed_at: Optional[float] = None

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "kind": self.kind.value,
            "key": self.key,
            "text": self.text,
            "value": self.value,
            "confidence": self.confidence,
            "importance": self.importance,
            "source": self.source,
            "status": self.status.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "expires_at": self.expires_at,
            "supersedes": self.supersedes,
            "superseded_by": self.superseded_by,
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
            "access_count": self.access_count,
            "last_accessed_at": self.last_accessed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, user_id: str) -> "MemoryItem":
        """Build from exported data, forcing ownership to ``user_id`` and
        re-scrubbing text/value so imports cannot smuggle secrets in."""
        text, scrubbed = scrub_secrets(str(data.get("text", "")))
        value, scrubbed_v = scrub_secrets(str(data.get("value", "")))
        metadata = dict(data.get("metadata") or {})
        if scrubbed or scrubbed_v:
            metadata["scrubbed_on_import"] = scrubbed + scrubbed_v
        try:
            kind = MemoryKind(str(data.get("kind", "fact")))
        except ValueError:
            kind = MemoryKind.FACT
        try:
            status = MemoryStatus(str(data.get("status", "active")))
        except ValueError:
            status = MemoryStatus.ACTIVE
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex),
            user_id=user_id,
            kind=kind,
            key=_norm_key(str(data.get("key") or "note")) or "note",
            text=text.strip(),
            value=value.strip(),
            confidence=_clamp01(data.get("confidence", 0.9), 0.9),
            importance=_clamp01(data.get("importance", 0.6), 0.6),
            source=str(data.get("source", "import")),
            status=status,
            created_at=float(data.get("created_at") or 0.0),
            updated_at=float(data.get("updated_at") or data.get("created_at") or 0.0),
            expires_at=(float(data["expires_at"])
                        if data.get("expires_at") is not None else None),
            supersedes=data.get("supersedes"),
            superseded_by=data.get("superseded_by"),
            tags=[str(t) for t in (data.get("tags") or [])],
            metadata=metadata,
            access_count=int(data.get("access_count") or 0),
            last_accessed_at=(float(data["last_accessed_at"])
                              if data.get("last_accessed_at") is not None else None),
        )


@dataclass(frozen=True)
class ExtractedMemory:
    kind: MemoryKind
    key: str
    value: str
    text: str
    confidence: float
    importance: float
    pattern: str          # name of the rule that fired (for debugging)


@dataclass(frozen=True)
class SearchResult:
    item: MemoryItem
    score: float
    matched_terms: tuple[str, ...] = ()


def _clamp01(value: Any, default: float) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------
# Rule-based extraction (Arabic + English)
# --------------------------------------------------------------------------

# Words that start a new clause after و ("وساكن...", "وعندي...",
# "وزوجتي اسمها..."); a captured value must stop before them.
_STARTER_WORDS = (
    r"أنا|انا|هو|هي|عمري|عندي|زوجتي|مراتي|زوجي|أخويا|اخويا|أختي|اختي|"
    r"صديقي|صديقتي|ابني|بنتي|أمي|امي|هدفي|مشروعي|شغلي|اسمي|ساكن|ساكنة|"
    r"عايش|عايشة|بحب|أحب|احب|مش|بشتغل|شغال|أفضل|افضل|بفضل|بتكلم|"
    r"أكره|اكره|بكره|لغتي|عيد")
# A captured value runs to the end of its clause: sentence punctuation, a
# comma, or a following "و<starter>" clause ends it.
_CLAUSE_END = (r"(?=\s*[.!؟?،,؛;\n]|\s+و(?:" + _STARTER_WORDS + r")\b"
               r"|\s+and\s+(?:i|my)\b|$)")
# 1-3 words (names, cities), stopping before a "و<verb>" clause starter
# such as وساكن / وبشتغل / وبحب so it is not swallowed into the value.
_CLAUSE_STARTER = r"(?:و(?:" + _STARTER_WORDS + r")\b|and\b)"
_SHORT = r"([\w\-']+(?:\s+(?!" + _CLAUSE_STARTER + r")[\w\-']+){0,2})"
_CLAUSE = r"(.+?)" + _CLAUSE_END                    # rest of clause

# Words that, if they trail a short capture, mean we over-captured.
_TRAILING_DROP = {
    "و", "وأنا", "وانا", "في", "من", "علي", "على", "the", "and", "in",
    "from", "a", "an", "جدا", "جداً", "كثير", "اوي", "أوي", "قوي",
}


def _clean_value(raw: str) -> str:
    value = re.sub(r"\s+", " ", (raw or "")).strip(" \t.!؟?،,؛;:\"'«»()")
    words = []
    for word in value.split():
        if normalize_text(word) in {"وأنا", "وانا"}:
            break  # a new clause started; the value ended before it
        words.append(word)
    while words and normalize_text(words[-1]) in _TRAILING_DROP:
        words.pop()
    value = " ".join(words)
    # "أفضل الشاي على القهوة" / "prefer tea over coffee": keep the winner.
    for sep in (" على ", " over ", " بدل ", " instead of "):
        if sep in value and len(value.split(sep)[0].split()) <= 4:
            value = value.split(sep)[0].strip()
            break
    return value[:_MAX_VALUE_LEN].strip()


@dataclass(frozen=True)
class _Rule:
    name: str
    pattern: re.Pattern[str]
    kind: MemoryKind
    key: str                    # may contain {rel} filled from a named group
    text_template: str          # {value} / {rel} placeholders
    confidence: float
    importance: float


def _rule(name, regex, kind, key, template, conf, imp):
    return _Rule(name, re.compile(regex, re.IGNORECASE), kind, key,
                 template, conf, imp)


_F, _P, _PE, _PR = (MemoryKind.FACT, MemoryKind.PREFERENCE,
                    MemoryKind.PERSON, MemoryKind.PROJECT)

# Order matters: specific/negated rules before the generic ones they
# would otherwise be swallowed by (e.g. "لا أحب" before "أحب").
_RULES: list[_Rule] = [
    # --- explicit "remember ..." -------------------------------------
    _rule("remember_ar", r"(?:تذكّر|تذكر|افتكر|خليك فاكر)\s+(?:أن|ان|إن)?\s*" + _CLAUSE,
          _F, "note:{value_key}", "{value}", 0.95, 0.85),
    _rule("remember_en", r"\bremember(?:\s+that)?\s+" + _CLAUSE,
          _F, "note:{value_key}", "{value}", 0.95, 0.85),
    # --- name ---------------------------------------------------------
    _rule("name_ar", r"(?:اسمي|إسمي|انا اسمي|أنا اسمي)\s+" + _SHORT,
          _F, "name", "اسم المستخدم {value}", 0.98, 0.95),
    _rule("call_me_ar", r"(?:ناديني|نادني|قولّي|قولي)\s+(?:يا\s+)?" + _SHORT,
          _F, "preferred_name", "يفضّل أن يُنادى {value}", 0.9, 0.85),
    _rule("name_en", r"\bmy name is\s+" + _SHORT,
          _F, "name", "User's name is {value}", 0.98, 0.95),
    _rule("call_me_en", r"\bcall me\s+" + _SHORT,
          _F, "preferred_name", "Prefers to be called {value}", 0.9, 0.85),
    # --- people / relations ------------------------------------------
    _rule("person_ar",
          r"(?P<rel>أخويا|اخويا|أخي|اخي|أختي|اختي|صديقي|صديقتي|صاحبي|"
          r"زوجتي|مراتي|زوجي|جوزي|ابني|بنتي|أمي|امي|أبي|ابويا|والدي|"
          r"والدتي|مديري|شريكي)\s+(?:اسمها|اسمه|إسمها|إسمه)?\s*" + _SHORT,
          _PE, "person:{rel}", "{rel}: {value}", 0.92, 0.8),
    _rule("person_en",
          r"\bmy (?P<rel>brother|sister|friend|wife|husband|son|daughter|"
          r"mother|father|mom|dad|boss|partner)(?:'s name)? is\s+" + _SHORT,
          _PE, "person:{rel}", "{rel}: {value}", 0.92, 0.8),
    # --- place --------------------------------------------------------
    _rule("city_ar", r"(?:ساكن|ساكنة|عايش|عايشة|أعيش|اعيش|مقيم|مقيمة)\s+في\s+" + _SHORT,
          _F, "city", "يسكن في {value}", 0.95, 0.85),
    _rule("city_en", r"\bi (?:live|am living|am based|reside) in\s+" + _SHORT,
          _F, "city", "Lives in {value}", 0.95, 0.85),
    _rule("origin_ar", r"(?:أنا|انا)\s+من\s+" + _SHORT,
          _F, "origin", "من {value}", 0.9, 0.75),
    _rule("origin_en", r"\bi(?:'m| am) from\s+" + _SHORT,
          _F, "origin", "From {value}", 0.9, 0.75),
    # --- work / study ---------------------------------------------------
    _rule("job_ar", r"(?:شغلي|مهنتي|وظيفتي)\s+(?:هو|هي)?\s*" + _CLAUSE,
          _F, "job", "يعمل {value}", 0.92, 0.8),
    _rule("work_as_ar", r"(?:بشتغل|أشتغل|اشتغل|أعمل|اعمل)(?!\s+على\s+مشروع)\s+(?:كـ?|في مجال\s+)?" + _CLAUSE,
          _F, "job", "يعمل {value}", 0.88, 0.8),
    _rule("job_en", r"\bi work as\s+(?:an?\s+)?" + _CLAUSE,
          _F, "job", "Works as {value}", 0.92, 0.8),
    _rule("job_en2", r"\bmy job is\s+" + _CLAUSE,
          _F, "job", "Job: {value}", 0.92, 0.8),
    _rule("study_ar", r"(?:بدرس|أدرس|ادرس|طالب في|بذاكر)\s+" + _CLAUSE,
          _F, "study", "يدرس {value}", 0.88, 0.75),
    _rule("study_en", r"\bi(?:'m| am) studying\s+" + _CLAUSE,
          _F, "study", "Studying {value}", 0.9, 0.75),
    # --- age / birthday / language / allergy ---------------------------
    _rule("age_ar", r"(?:عمري|عندي)\s+(\d{1,3})\s*(?:سنة|سنه|سنين|عام)?\b",
          _F, "age", "العمر {value}", 0.95, 0.7),
    _rule("age_en", r"\bi(?:'m| am)\s+(\d{1,3})\s+years old\b",
          _F, "age", "Age {value}", 0.95, 0.7),
    _rule("birthday_ar", r"(?:عيد ميلادي|يوم ميلادي)\s+(?:في|يوم)?\s*" + _CLAUSE,
          _F, "birthday", "عيد ميلاده {value}", 0.92, 0.8),
    _rule("birthday_en", r"\bmy birthday is\s+" + _CLAUSE,
          _F, "birthday", "Birthday: {value}", 0.92, 0.8),
    _rule("allergy_ar", r"(?:عندي حساسية|حساسية|بتحسس)\s+(?:من|ضد)?\s*" + _CLAUSE,
          _F, "allergy", "حساسية من {value}", 0.95, 0.95),
    _rule("allergy_en", r"\bi(?:'m| am) allergic to\s+" + _CLAUSE,
          _F, "allergy", "Allergic to {value}", 0.95, 0.95),
    _rule("language_ar", r"(?:بتكلم|أتكلم|اتكلم|لغتي)\s+" + _CLAUSE,
          _F, "language", "يتكلم {value}", 0.88, 0.7),
    _rule("language_en", r"\bi speak\s+" + _CLAUSE,
          _F, "language", "Speaks {value}", 0.9, 0.7),
    # --- project / goal --------------------------------------------------
    _rule("project_ar",
          r"(?:مشروعي|المشروع بتاعي)\s+(?:اسمه|إسمه|هو)?\s*" + _CLAUSE,
          _PR, "project", "مشروعه: {value}", 0.92, 0.85),
    _rule("project_work_ar",
          r"(?:بشتغل على|أشتغل على|اشتغل على|شغال على|بعمل)\s+مشروع\s+" + _CLAUSE,
          _PR, "project", "يعمل على مشروع {value}", 0.9, 0.85),
    _rule("project_en", r"\bmy project is\s+(?:called\s+)?" + _CLAUSE,
          _PR, "project", "Project: {value}", 0.92, 0.85),
    _rule("project_work_en", r"\bi(?:'m| am) working on\s+(?:a project\s+)?" + _CLAUSE,
          _PR, "project", "Working on {value}", 0.85, 0.8),
    _rule("goal_ar", r"(?:هدفي|الهدف بتاعي)\s+(?:هو|إن|ان)?\s*" + _CLAUSE,
          _F, "goal", "هدفه: {value}", 0.9, 0.8),
    _rule("goal_en", r"\bmy goal is\s+(?:to\s+)?" + _CLAUSE,
          _F, "goal", "Goal: {value}", 0.9, 0.8),
    # --- preferences: dislike before like --------------------------------
    _rule("dislike_ar", r"(?:لا أحب|لا احب|مش بحب|مبحبش|أكره|اكره|بكره)\s+" + _CLAUSE,
          _P, "dislike:{value_key}", "لا يحب {value}", 0.9, 0.65),
    _rule("dislike_en", r"\bi (?:don'?t|do not|hate|dislike|can'?t stand)\s+"
          r"(?:like\s+|love\s+)?" + _CLAUSE,
          _P, "dislike:{value_key}", "Dislikes {value}", 0.9, 0.65),
    _rule("prefer_ar", r"(?:أفضّل|أفضل|افضل|بفضّل|بفضل)\s+" + _CLAUSE,
          _P, "prefer:{value_key}", "يفضّل {value}", 0.92, 0.7),
    _rule("prefer_en", r"\bi prefer\s+" + _CLAUSE,
          _P, "prefer:{value_key}", "Prefers {value}", 0.92, 0.7),
    _rule("like_ar", r"(?:بحب|أحب|احب|بعشق|أعشق|اعشق|بيعجبني|يعجبني)\s+" + _CLAUSE,
          _P, "like:{value_key}", "يحب {value}", 0.88, 0.6),
    _rule("like_en", r"\bi (?:really\s+)?(?:like|love|enjoy|adore)\s+" + _CLAUSE,
          _P, "like:{value_key}", "Likes {value}", 0.88, 0.6),
    _rule("favorite_ar", r"(?:المفضل عندي|المفضلة عندي|أكتر حاجة بحبها)\s+(?:هو|هي)?\s*" + _CLAUSE,
          _P, "favorite", "المفضل: {value}", 0.9, 0.7),
    _rule("favorite_en", r"\bmy favou?rite\s+\w+\s+is\s+" + _CLAUSE,
          _P, "favorite", "Favorite: {value}", 0.9, 0.7),
]

_QUESTION_START = re.compile(
    r"^\s*(?:هل|إيه|ايه|ما|ماذا|من|متى|امتى|فين|أين|ليه|لماذا|ازاي|إزاي|كيف|"
    r"what|where|when|who|why|how|is|are|do|does|can|could)\b", re.IGNORECASE)


def _looks_like_question(sentence: str) -> bool:
    s = sentence.strip()
    return s.endswith(("?", "؟")) or bool(_QUESTION_START.match(s))


def extract_memories(text: str) -> list[ExtractedMemory]:
    """Extract candidate memories from one user message (pure function).

    Questions yield nothing (asking is not stating), sentences bearing a
    secret are skipped entirely, and duplicates within the message are
    collapsed. At most one extraction per ``(kind, key)`` slot per call,
    except ``like:``/``dislike:``/``prefer:``/``note:`` slots which are
    keyed by their value and may repeat with different values.
    """
    if not text or not text.strip():
        return []
    results: list[ExtractedMemory] = []
    seen: set[tuple[MemoryKind, str, str]] = set()
    taken_slots: set[tuple[MemoryKind, str]] = set()

    sentences = re.split(r"(?<=[.!؟?\n])\s+", text.strip())
    for sentence in sentences:
        if _looks_like_question(sentence) or contains_secret(sentence):
            continue
        for rule in _RULES:
            for match in rule.pattern.finditer(sentence):
                raw = match.group(match.lastindex or 1)
                value = _clean_value(raw)
                if len(value) < 2 or contains_secret(value):
                    continue
                rel = ""
                if "rel" in rule.pattern.groupindex:
                    rel = match.group("rel").strip()
                value_key = "_".join(tokenize(value)[:4]) or _norm_key(value)
                key = _norm_key(rule.key.format(rel=rel, value_key=value_key))
                slot = (rule.kind, key)
                dedupe = (rule.kind, key, _norm_value(value))
                if dedupe in seen or slot in taken_slots:
                    continue
                seen.add(dedupe)
                taken_slots.add(slot)
                rendered = rule.text_template.format(value=value, rel=rel)
                results.append(ExtractedMemory(
                    kind=rule.kind, key=key, value=value, text=rendered,
                    confidence=rule.confidence, importance=rule.importance,
                pattern=rule.name))
    # "مش بحب القهوة" also matches the bare "بحب" rule; a dislike of a
    # value cancels a like/prefer of the same value in this message.
    disliked = {_norm_value(r.value) for r in results
                if r.key.startswith("dislike:")}
    if disliked:
        results = [r for r in results
                   if r.key.startswith("dislike:")
                   or _norm_value(r.value) not in disliked]
    return results


# --------------------------------------------------------------------------
# The store
# --------------------------------------------------------------------------

class MemoryStore:
    """Per-user long-term memory with strict isolation.

    ``path`` optionally persists the whole store as JSON (atomic writes).
    ``clock`` is injectable for deterministic tests. All public methods
    are thread-safe.
    """

    def __init__(self, path: Optional[str | Path] = None, *,
                 clock: Callable[[], float] = time.time) -> None:
        self._path = Path(path) if path else None
        self._clock = clock
        self._lock = threading.RLock()
        self._users: dict[str, dict[str, MemoryItem]] = {}
        if self._path and self._path.exists():
            self._load_file()

    # -- validation helpers ---------------------------------------------
    @staticmethod
    def _require_user(user_id: str) -> str:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        return user_id.strip()

    def _bucket(self, user_id: str, *, create: bool = False) -> dict[str, MemoryItem]:
        if create:
            return self._users.setdefault(user_id, {})
        return self._users.get(user_id, {})

    def _refresh_expiry(self, item: MemoryItem, now: float) -> None:
        if item.status is MemoryStatus.ACTIVE and item.is_expired(now):
            item.status = MemoryStatus.EXPIRED

    # -- adding ----------------------------------------------------------
    def add(self, user_id: str, text: str, *,
            kind: MemoryKind | str = MemoryKind.FACT,
            key: Optional[str] = None,
            value: str = "",
            confidence: float = 0.9,
            importance: Optional[float] = None,
            source: str = "explicit",
            ttl_seconds: Optional[float] = None,
            expires_at: Optional[float] = None,
            tags: Iterable[str] = (),
            metadata: Optional[dict[str, Any]] = None) -> MemoryItem:
        """Store one memory, superseding a conflicting active value in the
        same ``(kind, key)`` slot and reinforcing an identical restatement.

        Secrets in ``text``/``value`` are redacted; a text that is nothing
        but a secret raises ``ValueError`` and stores nothing.
        """
        user_id = self._require_user(user_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        kind = MemoryKind(kind)
        clean_text, scrubbed = scrub_secrets(text.strip()[:_MAX_TEXT_LEN])
        clean_value, scrubbed_v = scrub_secrets((value or "").strip()[:_MAX_VALUE_LEN])
        if not clean_text.replace(REDACTED, "").strip(" :،.-"):
            raise ValueError("refusing to store a secret as memory")
        meta = dict(metadata or {})
        if scrubbed or scrubbed_v:
            meta["scrubbed"] = scrubbed + scrubbed_v
        slot_key = _norm_key(key) if key else self._derive_key(kind, clean_text)
        now = self._clock()
        if expires_at is None and ttl_seconds is not None:
            if ttl_seconds <= 0:
                raise ValueError("ttl_seconds must be positive")
            expires_at = now + ttl_seconds

        with self._lock:
            bucket = self._bucket(user_id, create=True)
            previous: Optional[MemoryItem] = None
            for item in bucket.values():
                self._refresh_expiry(item, now)
                if (item.kind is kind and item.key == slot_key
                        and item.status is MemoryStatus.ACTIVE):
                    previous = item
                    break

            if previous is not None and self._same_value(previous, clean_value, clean_text):
                # Restatement: reinforce instead of duplicating.
                previous.confidence = max(previous.confidence, _clamp01(confidence, 0.9))
                if importance is not None:
                    previous.importance = max(previous.importance, _clamp01(importance, 0.6))
                previous.updated_at = now
                previous.access_count += 1
                previous.last_accessed_at = now
                if expires_at is not None:
                    previous.expires_at = expires_at
                self._save_file()
                return previous

            item = MemoryItem(
                id=uuid.uuid4().hex,
                user_id=user_id,
                kind=kind,
                key=slot_key,
                text=clean_text,
                value=clean_value,
                confidence=_clamp01(confidence, 0.9),
                importance=(_clamp01(importance, 0.6) if importance is not None
                            else _KIND_IMPORTANCE[kind]),
                source=source or "explicit",
                created_at=now,
                updated_at=now,
                expires_at=expires_at,
                supersedes=previous.id if previous else None,
                tags=[str(t) for t in tags],
                metadata=meta,
            )
            if previous is not None:
                previous.status = MemoryStatus.SUPERSEDED
                previous.superseded_by = item.id
                previous.updated_at = now
            bucket[item.id] = item
            self._save_file()
            return item

    @staticmethod
    def _same_value(item: MemoryItem, value: str, text: str) -> bool:
        if value and item.value:
            return _norm_value(value) == _norm_value(item.value)
        return _norm_value(text) == _norm_value(item.text)

    @staticmethod
    def _derive_key(kind: MemoryKind, text: str) -> str:
        words = tokenize(text)[:4]
        return f"{kind.value}:{'_'.join(words)}" if words else kind.value

    def learn_from_message(self, user_id: str, message: str, *,
                           source: str = "message") -> list[MemoryItem]:
        """Extract memories from a user message and store them.

        Returns the stored (or reinforced) items; empty when the message
        states nothing memorable, asks a question, or only carries secrets.
        """
        self._require_user(user_id)
        stored: list[MemoryItem] = []
        for found in extract_memories(message):
            stored.append(self.add(
                user_id, found.text, kind=found.kind, key=found.key,
                value=found.value, confidence=found.confidence,
                importance=found.importance, source=source,
                metadata={"pattern": found.pattern}))
        return stored

    # -- reading ---------------------------------------------------------
    def get(self, user_id: str, memory_id: str) -> Optional[MemoryItem]:
        """Fetch by id; returns None for another user's id (isolation)."""
        user_id = self._require_user(user_id)
        with self._lock:
            item = self._bucket(user_id).get(memory_id)
            if item is not None:
                self._refresh_expiry(item, self._clock())
            return item

    def list(self, user_id: str, *, kind: Optional[MemoryKind | str] = None,
             status: Optional[MemoryStatus | str] = MemoryStatus.ACTIVE,
             limit: Optional[int] = None) -> list[MemoryItem]:
        """List a user's memories, most important/recent first.

        ``status=None`` includes superseded and expired versions.
        """
        user_id = self._require_user(user_id)
        kind = MemoryKind(kind) if kind is not None else None
        status = MemoryStatus(status) if status is not None else None
        now = self._clock()
        with self._lock:
            items = []
            for item in self._bucket(user_id).values():
                self._refresh_expiry(item, now)
                if kind is not None and item.kind is not kind:
                    continue
                if status is not None and item.status is not status:
                    continue
                items.append(item)
        items.sort(key=lambda i: (i.importance, i.updated_at), reverse=True)
        return items[:limit] if limit is not None else items

    def history(self, user_id: str, key: str, *,
                kind: Optional[MemoryKind | str] = None) -> list[MemoryItem]:
        """All versions of a slot, oldest first (the conflict trail)."""
        user_id = self._require_user(user_id)
        kind = MemoryKind(kind) if kind is not None else None
        slot_key = _norm_key(key)
        now = self._clock()
        with self._lock:
            versions = []
            for item in self._bucket(user_id).values():
                self._refresh_expiry(item, now)
                if item.key == slot_key and (kind is None or item.kind is kind):
                    versions.append(item)
        versions.sort(key=lambda i: i.created_at)
        return versions

    def count(self, user_id: str, *, active_only: bool = True) -> int:
        status = MemoryStatus.ACTIVE if active_only else None
        return len(self.list(user_id, status=status))

    def stats(self, user_id: str) -> dict[str, Any]:
        items = self.list(user_id, status=None)
        by_kind: dict[str, int] = {}
        by_status: dict[str, int] = {}
        for item in items:
            by_kind[item.kind.value] = by_kind.get(item.kind.value, 0) + 1
            by_status[item.status.value] = by_status.get(item.status.value, 0) + 1
        return {"user_id": self._require_user(user_id), "total": len(items),
                "by_kind": by_kind, "by_status": by_status}

    # -- expiry / forgetting ---------------------------------------------
    def purge_expired(self, user_id: Optional[str] = None) -> int:
        """Hard-delete expired items (one user, or all). Returns count."""
        now = self._clock()
        removed = 0
        with self._lock:
            user_ids = [self._require_user(user_id)] if user_id else list(self._users)
            for uid in user_ids:
                bucket = self._bucket(uid)
                dead = [mid for mid, item in bucket.items() if item.is_expired(now)]
                for mid in dead:
                    del bucket[mid]
                removed += len(dead)
            if removed:
                self._save_file()
        return removed

    def forget(self, user_id: str, *, memory_id: Optional[str] = None,
               key: Optional[str] = None, kind: Optional[MemoryKind | str] = None,
               query: Optional[str] = None) -> int:
        """Permanently delete matching memories; returns how many.

        Select by ``memory_id``, by slot ``key`` (all its versions), or by
        ``query`` (items whose text/value contain every query term).
        ``kind`` narrows any selector. With no selector, deletes nothing —
        use :meth:`forget_user` to wipe a user entirely.
        """
        user_id = self._require_user(user_id)
        if memory_id is None and key is None and query is None:
            return 0
        kind = MemoryKind(kind) if kind is not None else None
        slot_key = _norm_key(key) if key else None
        terms = set(tokenize(query)) if query else set()
        if query and not terms:
            return 0
        removed = 0
        with self._lock:
            bucket = self._bucket(user_id)
            for mid, item in list(bucket.items()):
                if kind is not None and item.kind is not kind:
                    continue
                if memory_id is not None and mid != memory_id:
                    continue
                if slot_key is not None and item.key != slot_key:
                    continue
                if terms:
                    haystack = set(tokenize(item.text + " " + item.value + " " + item.key))
                    if not terms.issubset(haystack):
                        continue
                del bucket[mid]
                removed += 1
            if removed:
                self._save_file()
        return removed

    def forget_user(self, user_id: str) -> int:
        """Delete every memory of one user (all versions). Returns count."""
        user_id = self._require_user(user_id)
        with self._lock:
            removed = len(self._users.pop(user_id, {}))
            if removed:
                self._save_file()
        return removed


    # -- search ------------------------------------------------------------
    def search(self, user_id: str, query: str = "", *,
               kind: Optional[MemoryKind | str] = None,
               limit: int = 10, min_score: float = 0.0,
               include_inactive: bool = False,
               touch: bool = True) -> list[SearchResult]:
        """Weighted search over one user's active memories.

        score = relevance x (0.6 + 0.4*importance)
                          x (0.7 + 0.3*recency)      # 30-day half-life
                          x (0.5 + 0.5*confidence)

        Relevance is the share of query terms matched (key/value hits
        weigh double, prefix matches half, exact phrase +bonus). An empty
        query browses by importance x recency. Returned items get their
        access counters bumped unless ``touch=False``.
        """
        user_id = self._require_user(user_id)
        if limit <= 0:
            return []
        kind = MemoryKind(kind) if kind is not None else None
        now = self._clock()
        terms = list(dict.fromkeys(tokenize(query or "")))
        phrase = normalize_text(query or "")
        results: list[SearchResult] = []

        with self._lock:
            for item in self._bucket(user_id).values():
                self._refresh_expiry(item, now)
                if not include_inactive and item.status is not MemoryStatus.ACTIVE:
                    continue
                if kind is not None and item.kind is not kind:
                    continue
                relevance, matched = self._relevance(item, terms, phrase)
                if terms and relevance <= 0:
                    continue
                age_days = max(0.0, (now - item.updated_at) / 86400.0)
                recency = math.pow(0.5, age_days / _RECENCY_HALF_LIFE_DAYS)
                base = relevance if terms else 1.0
                score = (base
                         * (0.6 + 0.4 * item.importance)
                         * (0.7 + 0.3 * recency)
                         * (0.5 + 0.5 * item.confidence))
                if score >= min_score:
                    results.append(SearchResult(item, round(score, 6), matched))
            results.sort(key=lambda r: (r.score, r.item.updated_at), reverse=True)
            results = results[:limit]
            if touch:
                for result in results:
                    result.item.access_count += 1
                    result.item.last_accessed_at = now
        return results

    @staticmethod
    def _relevance(item: MemoryItem, terms: list[str],
                   phrase: str) -> tuple[float, tuple[str, ...]]:
        if not terms:
            return 0.0, ()
        strong = set(tokenize(item.key.replace(":", " ").replace("_", " ")
                              + " " + item.value))
        weak = set(tokenize(item.text + " " + " ".join(item.tags)))
        gained = 0.0
        matched: list[str] = []
        for term in terms:
            if term in strong:
                gained += 2.0
                matched.append(term)
            elif term in weak:
                gained += 1.0
                matched.append(term)
            elif len(term) >= 4 and any(
                    tok.startswith(term) or term.startswith(tok)
                    for tok in strong | weak if len(tok) >= 4):
                gained += 0.5
                matched.append(term)
        relevance = gained / (2.0 * len(terms))
        if len(phrase) >= 4 and phrase in normalize_text(item.text + " " + item.value):
            relevance += 0.5
        return relevance, tuple(matched)

    # -- context recall ------------------------------------------------------
    _RECALL_HEADINGS = (
        (MemoryKind.FACT, "حقائق عن المستخدم"),
        (MemoryKind.PREFERENCE, "تفضيلات المستخدم"),
        (MemoryKind.PERSON, "أشخاص يعرفهم"),
        (MemoryKind.PROJECT, "مشاريعه"),
        (MemoryKind.NOTE, "ملاحظات"),
    )

    def recall_for_context(self, user_id: str, query: str = "", *,
                           max_items: int = 12,
                           max_chars: int = 1500) -> str:
        """Render the most relevant memories as a prompt-ready block.

        With a query, items are ranked by search score; without one, by
        importance and recency. Grouped by kind, capped by items/chars.
        Returns "" when the user has no active memories.
        """
        user_id = self._require_user(user_id)
        if query and tokenize(query):
            ranked = [r.item for r in self.search(
                user_id, query, limit=max_items)]
            if len(ranked) < max_items:
                # Fill remaining room with top standing memories.
                seen = {i.id for i in ranked}
                ranked += [i for i in self.list(user_id)
                           if i.id not in seen][:max_items - len(ranked)]
        else:
            ranked = self.list(user_id, limit=max_items)
        if not ranked:
            return ""

        lines: list[str] = []
        used = 0
        for kind, heading in self._RECALL_HEADINGS:
            group = [i for i in ranked if i.kind is kind]
            if not group:
                continue
            block = [f"## {heading}"] + [f"- {i.text}" for i in group]
            block_len = sum(len(line) + 1 for line in block)
            if lines and used + block_len > max_chars:
                # Trim this group line by line to fit the budget.
                block = [block[0]]
                for line in [f"- {i.text}" for i in group]:
                    if used + sum(len(x) + 1 for x in block) + len(line) + 1 > max_chars:
                        break
                    block.append(line)
                if len(block) == 1:
                    continue
                block_len = sum(len(line) + 1 for line in block)
            lines.extend(block)
            used += block_len
        return "\n".join(lines)

    # -- export / import ------------------------------------------------------
    def export(self, user_id: str, *, include_inactive: bool = True) -> dict[str, Any]:
        """Export one user's memories as a JSON-serializable dict."""
        user_id = self._require_user(user_id)
        status = None if include_inactive else MemoryStatus.ACTIVE
        items = self.list(user_id, status=status)
        items.sort(key=lambda i: i.created_at)
        return {
            "version": EXPORT_VERSION,
            "user_id": user_id,
            "exported_at": self._clock(),
            "items": [item.to_dict() for item in items],
        }

    def export_json(self, user_id: str, **kwargs: Any) -> str:
        return json.dumps(self.export(user_id, **kwargs),
                          ensure_ascii=False, indent=2)

    def import_data(self, user_id: str, data: dict[str, Any], *,
                    replace: bool = False) -> int:
        """Import an exported payload into ``user_id``'s memory.

        Ownership is forced to ``user_id`` regardless of what the payload
        claims, secrets are re-scrubbed, and ids colliding with existing
        items of this user are regenerated. ``replace=True`` wipes the
        user's current memories first. Returns items imported.
        """
        user_id = self._require_user(user_id)
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise ValueError("import payload must be a dict with an 'items' list")
        now = self._clock()
        imported = 0
        with self._lock:
            if replace:
                self._users.pop(user_id, None)
            bucket = self._bucket(user_id, create=True)
            for raw in data["items"]:
                if not isinstance(raw, dict):
                    continue
                item = MemoryItem.from_dict(raw, user_id=user_id)
                if not item.text:
                    continue
                if item.id in bucket:
                    item.id = uuid.uuid4().hex
                if not item.created_at:
                    item.created_at = now
                if not item.updated_at:
                    item.updated_at = item.created_at
                self._refresh_expiry(item, now)
                bucket[item.id] = item
                imported += 1
            if imported or replace:
                self._save_file()
        return imported

    def import_json(self, user_id: str, payload: str, **kwargs: Any) -> int:
        try:
            data = json.loads(payload)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        return self.import_data(user_id, data, **kwargs)

    # -- file persistence -------------------------------------------------------
    def _save_file(self) -> None:
        if self._path is None:
            return
        payload = {
            "version": EXPORT_VERSION,
            "users": {
                uid: [item.to_dict() for item in bucket.values()]
                for uid, bucket in self._users.items()
            },
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._path)  # atomic on POSIX

    def _load_file(self) -> None:
        assert self._path is not None
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load memory file {self._path}: {exc}") from exc
        users = payload.get("users") if isinstance(payload, dict) else None
        if not isinstance(users, dict):
            raise ValueError(f"memory file {self._path} has no 'users' object")
        for uid, raw_items in users.items():
            bucket = self._bucket(str(uid), create=True)
            for raw in raw_items or []:
                if isinstance(raw, dict):
                    item = MemoryItem.from_dict(raw, user_id=str(uid))
                    if item.text:
                        bucket[item.id] = item
