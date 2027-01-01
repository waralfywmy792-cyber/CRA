"""نظام الشات العربي لمساعد ذكاء اصطناعي أصلي.

محادثات ورسائل لكل مستخدم مع عزل ملكية صارم، تجميع سياق بميزانية
توكنز تقريبية، بحث عربي، تثبيت/أرشفة/حذف، وتصدير Markdown/JSON.

التخزين الافتراضي in-memory خلف واجهة :class:`ChatRepository` واضحة،
بحيث يمكن استبدالها بتنفيذ SQLite يطابق نفس الواجهة دون لمس الخدمة.
Python 3.11+، المكتبة القياسية فقط.
"""

from __future__ import annotations

import copy
import json
import math
import re
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Iterable, Protocol, runtime_checkable

__all__ = [
    "Role", "ChatLimits", "Conversation", "Message", "Page", "SearchHit",
    "ContextWindow", "UserStats", "ChatRepository", "InMemoryRepository",
    "ChatService", "ChatError", "ValidationError", "NotFoundError",
    "LimitExceededError", "estimate_tokens", "normalize_for_search",
    "generate_title", "DEFAULT_TITLE",
]

DEFAULT_TITLE = "محادثة جديدة"
MESSAGE_OVERHEAD_TOKENS = 4   # تكلفة تقريبية لكل رسالة في السياق (دور + فواصل)
CONTEXT_PRIMING_TOKENS = 3    # تكلفة بداية ثابتة لأي نافذة سياق
_TRUNCATION_MARK = "…"


# --------------------------------------------------------------------------- #
# الأخطاء
# --------------------------------------------------------------------------- #
class ChatError(Exception):
    """الخطأ الأساسي لنظام الشات."""


class ValidationError(ChatError, ValueError):
    """مدخل غير صالح (نوع، فراغ، قيمة خارج النطاق...)."""


class NotFoundError(ChatError, LookupError):
    """المحادثة/الرسالة غير موجودة — أو ليست ملك هذا المستخدم.

    عمدًا لا نميّز بين الحالتين حتى لا يتسرّب وجود محادثات الآخرين.
    """


class LimitExceededError(ChatError):
    """تجاوز حدّ حجم/عدد مضبوط في :class:`ChatLimits`."""


# --------------------------------------------------------------------------- #
# الأدوار والحدود
# --------------------------------------------------------------------------- #
class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"

    @classmethod
    def coerce(cls, value: "Role | str") -> "Role":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value.strip().lower())
            except ValueError:
                pass
        raise ValidationError(f"دور غير صالح: {value!r}")

    @property
    def label_ar(self) -> str:
        return {"user": "المستخدم", "assistant": "المساعد",
                "system": "النظام", "tool": "أداة"}[self.value]


@dataclass(frozen=True)
class ChatLimits:
    """حدود الحجم والعدد؛ كلها قابلة للضبط عند إنشاء الخدمة."""

    max_title_chars: int = 120
    max_content_chars: int = 32_000
    max_user_id_chars: int = 128
    max_tool_name_chars: int = 64
    max_conversations_per_user: int = 1_000
    max_messages_per_conversation: int = 10_000
    max_metadata_bytes: int = 8_192
    max_page_size: int = 200
    default_page_size: int = 50
    default_context_tokens: int = 4_096
    max_context_tokens: int = 200_000
    title_max_chars: int = 48
    title_max_words: int = 8

    def __post_init__(self) -> None:
        for name in ("max_title_chars", "max_content_chars", "max_user_id_chars",
                     "max_tool_name_chars", "max_conversations_per_user",
                     "max_messages_per_conversation", "max_metadata_bytes",
                     "max_page_size", "default_page_size",
                     "default_context_tokens", "max_context_tokens",
                     "title_max_chars", "title_max_words"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValidationError(f"الحد {name} يجب أن يكون عددًا صحيحًا موجبًا")
        if self.default_page_size > self.max_page_size:
            raise ValidationError("default_page_size أكبر من max_page_size")
        if self.default_context_tokens > self.max_context_tokens:
            raise ValidationError("default_context_tokens أكبر من max_context_tokens")


# --------------------------------------------------------------------------- #
# تقدير التوكنز والتطبيع العربي والعناوين
# --------------------------------------------------------------------------- #
def estimate_tokens(text: str) -> int:
    """تقدير تقريبي لعدد التوكنز دون أي مكتبة خارجية.

    أوزان لكل حرف: العربية أثقل قليلًا من اللاتينية (التوكنايزرات الشائعة
    تقطّع العربية أكثر)، علامات الترقيم أثقل، والمسافات شبه مجانية.
    الهدف ميزانية سياق آمنة تقريبيًا، لا عدّ مطابق لنموذج بعينه.
    """
    if not isinstance(text, str):
        raise ValidationError("النص يجب أن يكون str")
    if not text:
        return 0
    total = 0.0
    for ch in text:
        code = ord(ch)
        if ch.isspace():
            total += 0.05
        elif 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F \
                or 0x08A0 <= code <= 0x08FF or 0xFB50 <= code <= 0xFDFF \
                or 0xFE70 <= code <= 0xFEFF:
            total += 0.45 if ch.isalpha() else 0.2
        elif ch.isascii() and ch.isalpha():
            total += 0.25
        elif ch.isdigit():
            total += 0.35
        elif unicodedata.category(ch).startswith("P"):
            total += 0.5
        elif 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF:
            total += 1.0
        else:
            total += 0.8
    return max(1, math.ceil(total))


_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_NORMALIZE_MAP = str.maketrans({
    "إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
    "ؤ": "و", "ئ": "ي", "ٰ": "", "ـ": "",
})


def normalize_for_search(text: str) -> str:
    """تطبيع للبحث فقط: تشكيل وتطويل يُحذفان، وهمزات/تاء مربوطة تُوحَّد."""
    if not isinstance(text, str):
        raise ValidationError("النص يجب أن يكون str")
    text = unicodedata.normalize("NFKC", text)
    text = _ARABIC_DIACRITICS.sub("", text)
    return text.translate(_NORMALIZE_MAP).casefold()


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """مثل normalize_for_search لكن مع خريطة مواضع للنص الأصلي (للمقتطفات)."""
    out: list[str] = []
    index_map: list[int] = []
    for i, ch in enumerate(text):
        piece = normalize_for_search(ch)
        for normalized_ch in piece:
            out.append(normalized_ch)
            index_map.append(i)
    return "".join(out), index_map


_GREETING_PREFIXES = (
    "السلام عليكم ورحمة الله وبركاته", "السلام عليكم", "مرحبا بك", "مرحباً",
    "مرحبا", "أهلا وسهلا", "اهلا وسهلا", "أهلاً", "اهلا", "هلا", "صباح الخير",
    "مساء الخير", "من فضلك", "لو سمحت", "لو تكرمت", "هل يمكنك", "هل تستطيع",
    "ممكن تساعدني", "ساعدني في", "أريد أن", "اريد ان", "عايز", "عاوز",
)
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MD_MARKS = re.compile(r"[#>*_~|\\]")
_SENTENCE_SPLIT = re.compile(r"[.؟?!\n؛;]+")
_LEADING_JUNK = re.compile(r"^[\s\-–—:：،,.؟?!؛;()\[\]{}'\"«»]+")
_TRAILING_JUNK = re.compile(r"[\s\-–—:：،,.؟?!؛;()\[\]{}'\"«»]+$")


def generate_title(text: str, *, max_chars: int = 48, max_words: int = 8) -> str:
    """عنوان عربي قصير من أول رسالة: أول جملة ذات معنى بعد تنظيفها."""
    if not isinstance(text, str):
        raise ValidationError("النص يجب أن يكون str")
    if max_chars <= 0 or max_words <= 0:
        raise ValidationError("حدود العنوان يجب أن تكون موجبة")
    cleaned = _CODE_FENCE.sub(" ", text)
    cleaned = _INLINE_CODE.sub(r"\1", cleaned)
    cleaned = _MD_LINK.sub(r"\1", cleaned)
    cleaned = _URL.sub(" ", cleaned)
    cleaned = _MD_MARKS.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    segment = ""
    for part in _SENTENCE_SPLIT.split(cleaned):
        part = _LEADING_JUNK.sub("", part).strip()
        # إسقاط التحيات/المقدمات المهذبة؛ جملة تحية وحدها تُتخطى كلها.
        changed = True
        while changed:
            changed = False
            for prefix in _GREETING_PREFIXES:
                if part.casefold().startswith(prefix.casefold()) and (
                        len(part) == len(prefix)
                        or not part[len(prefix)].isalpha()):
                    rest = _LEADING_JUNK.sub("", part[len(prefix):]).strip()
                    part, changed = rest, True
                    break
        if len(part) >= 3:
            segment = part
            break
    if not segment:
        return DEFAULT_TITLE

    words = segment.split()
    truncated = len(words) > max_words
    title = " ".join(words[:max_words])
    title = _TRAILING_JUNK.sub("", title).strip()
    if len(title) > max_chars:
        cut = title[:max_chars].rsplit(" ", 1)[0].strip() or title[:max_chars]
        title, truncated = _TRAILING_JUNK.sub("", cut).strip(), True
    if not title:
        return DEFAULT_TITLE
    return title + _TRUNCATION_MARK if truncated else title


def _truncate_to_tokens(text: str, token_budget: int) -> str:
    """قصّ النص (من آخره) حتى يدخل في ميزانية التوكنز، مع علامة قصّ."""
    if token_budget <= 0:
        return ""
    if estimate_tokens(text) <= token_budget:
        return text
    mark_tokens = estimate_tokens(_TRUNCATION_MARK)
    if token_budget <= mark_tokens:
        return _TRUNCATION_MARK
    lo, hi = 0, len(text)
    while lo < hi:  # بحث ثنائي عن أطول بادئة تدخل في الميزانية
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) + mark_tokens <= token_budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + _TRUNCATION_MARK


# --------------------------------------------------------------------------- #
# الكيانات
# --------------------------------------------------------------------------- #
def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


@dataclass
class Conversation:
    id: str
    user_id: str
    title: str = DEFAULT_TITLE
    pinned: bool = False
    archived: bool = False
    created_at: float = 0.0
    updated_at: float = 0.0
    message_count: int = 0
    total_tokens: int = 0
    role_counts: dict[str, int] = field(default_factory=dict)
    last_message_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "user_id": self.user_id, "title": self.title,
            "pinned": self.pinned, "archived": self.archived,
            "created_at": _iso(self.created_at),
            "updated_at": _iso(self.updated_at),
            "message_count": self.message_count,
            "total_tokens": self.total_tokens,
            "role_counts": dict(self.role_counts),
            "last_message_at": _iso(self.last_message_at)
            if self.last_message_at is not None else None,
            "metadata": copy.deepcopy(self.metadata),
        }


@dataclass
class Message:
    id: str
    conversation_id: str
    user_id: str
    role: Role
    content: str
    seq: int                      # ترتيب ثابت داخل المحادثة يبدأ من 1
    created_at: float = 0.0
    edited_at: float | None = None
    token_estimate: int = 0
    tool_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "conversation_id": self.conversation_id,
            "user_id": self.user_id, "role": self.role.value,
            "content": self.content, "seq": self.seq,
            "created_at": _iso(self.created_at),
            "edited_at": _iso(self.edited_at) if self.edited_at else None,
            "token_estimate": self.token_estimate,
            "tool_name": self.tool_name,
            "metadata": copy.deepcopy(self.metadata),
        }

    def to_prompt(self) -> dict[str, str]:
        """صيغة جاهزة لواجهات نماذج اللغة: role/content فقط."""
        return {"role": self.role.value, "content": self.content}


@dataclass(frozen=True)
class Page:
    items: list
    total: int
    limit: int
    offset: int

    @property
    def has_next(self) -> bool:
        return self.offset + len(self.items) < self.total

    @property
    def has_prev(self) -> bool:
        return self.offset > 0

    @property
    def page_count(self) -> int:
        return math.ceil(self.total / self.limit) if self.total else 0

    @property
    def page_number(self) -> int:
        return self.offset // self.limit + 1 if self.limit else 1


@dataclass(frozen=True)
class SearchHit:
    message: Message
    conversation_id: str
    conversation_title: str
    snippet: str
    match_start: int              # موضع التطابق داخل المحتوى الأصلي


@dataclass(frozen=True)
class ContextWindow:
    messages: list[Message]       # بترتيب المحادثة، وقد تُقصّ نسخ منها
    total_tokens: int             # شامل overhead الرسائل والتهيئة
    token_budget: int
    truncated: bool               # قُصّ محتوى أو حُذفت رسائل
    omitted_count: int            # رسائل لم تدخل النافذة أصلًا

    def to_prompt_messages(self) -> list[dict[str, str]]:
        return [m.to_prompt() for m in self.messages]


@dataclass(frozen=True)
class UserStats:
    user_id: str
    conversations: int
    active: int
    archived: int
    pinned: int
    messages: int
    total_tokens: int
    role_counts: dict[str, int]

    @property
    def avg_messages_per_conversation(self) -> float:
        return self.messages / self.conversations if self.conversations else 0.0


# --------------------------------------------------------------------------- #
# واجهة التخزين (قابلة للاستبدال بـ SQLite)
# --------------------------------------------------------------------------- #
@runtime_checkable
class ChatRepository(Protocol):
    """عقد التخزين. أي تنفيذ (ذاكرة/SQLite/...) يطابق هذه الدوال يعمل.

    التنفيذ مسؤول عن نسخ الكيانات عند الحفظ والقراءة حتى لا تتسرّب
    تعديلات خارجية إلى المخزن، وعن أمان الخيوط إن لزم.
    """

    def save_conversation(self, conversation: Conversation) -> None: ...
    def get_conversation(self, conversation_id: str) -> Conversation | None: ...
    def delete_conversation(self, conversation_id: str) -> bool: ...
    def list_conversations(self, user_id: str) -> list[Conversation]: ...
    def count_conversations(self, user_id: str) -> int: ...
    def save_message(self, message: Message) -> None: ...
    def get_message(self, message_id: str) -> Message | None: ...
    def delete_message(self, message_id: str) -> bool: ...
    def list_messages(self, conversation_id: str) -> list[Message]: ...
    def delete_messages(self, conversation_id: str) -> int: ...


class InMemoryRepository:
    """تخزين in-memory آمن للخيوط، بنسخ عميق عند الحفظ والقراءة."""

    def __init__(self) -> None:
        self._conversations: dict[str, Conversation] = {}
        self._messages: dict[str, Message] = {}
        self._by_conversation: dict[str, list[str]] = {}
        self._lock = threading.RLock()

    def save_conversation(self, conversation: Conversation) -> None:
        with self._lock:
            self._conversations[conversation.id] = copy.deepcopy(conversation)
            self._by_conversation.setdefault(conversation.id, [])

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        with self._lock:
            found = self._conversations.get(conversation_id)
            return copy.deepcopy(found) if found else None

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock:
            if conversation_id not in self._conversations:
                return False
            for message_id in self._by_conversation.pop(conversation_id, []):
                self._messages.pop(message_id, None)
            del self._conversations[conversation_id]
            return True

    def list_conversations(self, user_id: str) -> list[Conversation]:
        with self._lock:
            return [copy.deepcopy(c) for c in self._conversations.values()
                    if c.user_id == user_id]

    def count_conversations(self, user_id: str) -> int:
        with self._lock:
            return sum(1 for c in self._conversations.values()
                       if c.user_id == user_id)

    def save_message(self, message: Message) -> None:
        with self._lock:
            is_new = message.id not in self._messages
            self._messages[message.id] = copy.deepcopy(message)
            ids = self._by_conversation.setdefault(message.conversation_id, [])
            if is_new:
                ids.append(message.id)

    def get_message(self, message_id: str) -> Message | None:
        with self._lock:
            found = self._messages.get(message_id)
            return copy.deepcopy(found) if found else None

    def delete_message(self, message_id: str) -> bool:
        with self._lock:
            message = self._messages.pop(message_id, None)
            if message is None:
                return False
            ids = self._by_conversation.get(message.conversation_id, [])
            if message_id in ids:
                ids.remove(message_id)
            return True

    def list_messages(self, conversation_id: str) -> list[Message]:
        with self._lock:
            messages = [copy.deepcopy(self._messages[mid])
                        for mid in self._by_conversation.get(conversation_id, [])
                        if mid in self._messages]
            return sorted(messages, key=lambda m: m.seq)

    def delete_messages(self, conversation_id: str) -> int:
        with self._lock:
            ids = self._by_conversation.get(conversation_id, [])
            for message_id in ids:
                self._messages.pop(message_id, None)
            count = len(ids)
            self._by_conversation[conversation_id] = []
            return count


# --------------------------------------------------------------------------- #
# تحقق المدخلات
# --------------------------------------------------------------------------- #
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _validate_user_id(user_id: Any, limits: ChatLimits) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValidationError("user_id يجب أن يكون نصًا غير فارغ")
    user_id = user_id.strip()
    if len(user_id) > limits.max_user_id_chars:
        raise LimitExceededError("user_id أطول من الحد المسموح")
    if _CONTROL_CHARS.search(user_id):
        raise ValidationError("user_id يحتوي حروف تحكم")
    return user_id


def _validate_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} يجب أن يكون نصًا غير فارغ")
    return value.strip()


def _validate_content(content: Any, limits: ChatLimits) -> str:
    if not isinstance(content, str):
        raise ValidationError("محتوى الرسالة يجب أن يكون نصًا")
    if "\x00" in content:
        raise ValidationError("محتوى الرسالة يحتوي حرف NUL")
    content = content.strip()
    if not content:
        raise ValidationError("محتوى الرسالة فارغ")
    if len(content) > limits.max_content_chars:
        raise LimitExceededError(
            f"الرسالة {len(content)} حرفًا والحد {limits.max_content_chars}")
    return content


def _validate_title(title: Any, limits: ChatLimits) -> str:
    if not isinstance(title, str):
        raise ValidationError("العنوان يجب أن يكون نصًا")
    title = re.sub(r"\s+", " ", title).strip()
    if not title:
        raise ValidationError("العنوان فارغ")
    if _CONTROL_CHARS.search(title):
        raise ValidationError("العنوان يحتوي حروف تحكم")
    if len(title) > limits.max_title_chars:
        raise LimitExceededError(
            f"العنوان {len(title)} حرفًا والحد {limits.max_title_chars}")
    return title


def _validate_metadata(metadata: Any, limits: ChatLimits) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValidationError("metadata يجب أن تكون dict")
    for key in metadata:
        if not isinstance(key, str) or not key:
            raise ValidationError("مفاتيح metadata يجب أن تكون نصوصًا غير فارغة")
    try:
        encoded = json.dumps(metadata, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"metadata غير قابلة للتسلسل JSON: {exc}") from exc
    if len(encoded.encode("utf-8")) > limits.max_metadata_bytes:
        raise LimitExceededError("metadata أكبر من الحد المسموح")
    return copy.deepcopy(metadata)


def _validate_pagination(limit: Any, offset: Any,
                         limits: ChatLimits) -> tuple[int, int]:
    if limit is None:
        limit = limits.default_page_size
    if not isinstance(limit, int) or isinstance(limit, bool) \
            or not 1 <= limit <= limits.max_page_size:
        raise ValidationError(f"limit يجب أن يكون بين 1 و{limits.max_page_size}")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValidationError("offset يجب أن يكون عددًا صحيحًا غير سالب")
    return limit, offset


def _paginate(items: list, limit: int, offset: int) -> Page:
    return Page(items=items[offset:offset + limit], total=len(items),
                limit=limit, offset=offset)


# --------------------------------------------------------------------------- #
# الخدمة
# --------------------------------------------------------------------------- #
class ChatService:
    """منطق الشات كاملًا فوق أي :class:`ChatRepository`.

    كل عملية تأخذ ``user_id`` وتتحقق من الملكية؛ محادثة مستخدم آخر
    تظهر كأنها غير موجودة (:class:`NotFoundError`) في كل المسارات.
    """

    def __init__(self, repository: ChatRepository | None = None,
                 limits: ChatLimits | None = None,
                 clock: Callable[[], float] = time.time,
                 id_factory: Callable[[], str] | None = None) -> None:
        self._repo = repository or InMemoryRepository()
        self._limits = limits or ChatLimits()
        self._clock = clock
        self._new_id = id_factory or (lambda: uuid.uuid4().hex)
        self._lock = threading.RLock()

    @property
    def limits(self) -> ChatLimits:
        return self._limits

    # -- مساعدات داخلية ---------------------------------------------------- #
    def _owned_conversation(self, user_id: str,
                            conversation_id: Any) -> Conversation:
        conversation_id = _validate_id(conversation_id, "conversation_id")
        conversation = self._repo.get_conversation(conversation_id)
        if conversation is None or conversation.user_id != user_id:
            raise NotFoundError("المحادثة غير موجودة")
        return conversation

    def _touch(self, conversation: Conversation) -> None:
        conversation.updated_at = self._clock()
        self._repo.save_conversation(conversation)

    @staticmethod
    def _apply_counter_delta(conversation: Conversation, message: Message,
                             sign: int) -> None:
        conversation.message_count += sign
        conversation.total_tokens += sign * message.token_estimate
        role = message.role.value
        conversation.role_counts[role] = \
            conversation.role_counts.get(role, 0) + sign
        if conversation.role_counts[role] <= 0:
            del conversation.role_counts[role]

    def _append_message(self, conversation: Conversation, role: Role,
                        content: str, metadata: dict[str, Any],
                        tool_name: str | None) -> Message:
        if conversation.message_count >= self._limits.max_messages_per_conversation:
            raise LimitExceededError("بلغت المحادثة حد الرسائل الأقصى")
        existing = self._repo.list_messages(conversation.id)
        seq = (existing[-1].seq + 1) if existing else 1
        now = self._clock()
        message = Message(
            id=self._new_id(), conversation_id=conversation.id,
            user_id=conversation.user_id, role=role, content=content, seq=seq,
            created_at=now, token_estimate=estimate_tokens(content),
            tool_name=tool_name, metadata=metadata)
        self._repo.save_message(message)
        self._apply_counter_delta(conversation, message, +1)
        conversation.last_message_at = now
        if role is Role.USER and conversation.title == DEFAULT_TITLE \
                and conversation.role_counts.get(Role.USER.value, 0) == 1:
            conversation.title = generate_title(
                content, max_chars=self._limits.title_max_chars,
                max_words=self._limits.title_max_words)
        conversation.updated_at = now
        self._repo.save_conversation(conversation)
        return message

    # -- إنشاء المحادثات --------------------------------------------------- #
    def create_conversation(self, user_id: str, title: str | None = None,
                            system_prompt: str | None = None,
                            first_message: str | None = None,
                            metadata: dict[str, Any] | None = None,
                            pinned: bool = False) -> Conversation:
        """محادثة جديدة؛ العنوان يُولَّد عربيًا من أول رسالة إن لم يُعطَ."""
        user_id = _validate_user_id(user_id, self._limits)
        clean_metadata = _validate_metadata(metadata, self._limits)
        clean_title = _validate_title(title, self._limits) \
            if title is not None else DEFAULT_TITLE
        clean_system = _validate_content(system_prompt, self._limits) \
            if system_prompt is not None else None
        clean_first = _validate_content(first_message, self._limits) \
            if first_message is not None else None
        if not isinstance(pinned, bool):
            raise ValidationError("pinned يجب أن يكون bool")
        with self._lock:
            if self._repo.count_conversations(user_id) \
                    >= self._limits.max_conversations_per_user:
                raise LimitExceededError("بلغ المستخدم حد المحادثات الأقصى")
            now = self._clock()
            conversation = Conversation(
                id=self._new_id(), user_id=user_id, title=clean_title,
                pinned=pinned, created_at=now, updated_at=now,
                metadata=clean_metadata)
            self._repo.save_conversation(conversation)
            if clean_system is not None:
                self._append_message(conversation, Role.SYSTEM,
                                     clean_system, {}, None)
            if clean_first is not None:
                self._append_message(conversation, Role.USER,
                                     clean_first, {}, None)
            return self._repo.get_conversation(conversation.id)  # type: ignore[return-value]

    def get_conversation(self, user_id: str,
                         conversation_id: str) -> Conversation:
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            return self._owned_conversation(user_id, conversation_id)

    def list_conversations(self, user_id: str, *, limit: int | None = None,
                           offset: int = 0, include_archived: bool = False,
                           only_archived: bool = False,
                           only_pinned: bool = False,
                           title_query: str | None = None,
                           sort: str = "updated_desc") -> Page:
        """قائمة محادثات المستخدم: المثبّتة أولًا افتراضيًا، مع ترقيم."""
        user_id = _validate_user_id(user_id, self._limits)
        limit, offset = _validate_pagination(limit, offset, self._limits)
        if sort not in ("updated_desc", "updated_asc", "created_desc",
                        "created_asc", "title_asc", "title_desc"):
            raise ValidationError(f"ترتيب غير صالح: {sort!r}")
        with self._lock:
            items = self._repo.list_conversations(user_id)
        if only_archived:
            items = [c for c in items if c.archived]
        elif not include_archived:
            items = [c for c in items if not c.archived]
        if only_pinned:
            items = [c for c in items if c.pinned]
        if title_query is not None:
            if not isinstance(title_query, str) or not title_query.strip():
                raise ValidationError("title_query فارغ")
            needle = normalize_for_search(title_query.strip())
            items = [c for c in items
                     if needle in normalize_for_search(c.title)]
        key_funcs: dict[str, Callable[[Conversation], Any]] = {
            "updated_desc": lambda c: -c.updated_at,
            "updated_asc": lambda c: c.updated_at,
            "created_desc": lambda c: -c.created_at,
            "created_asc": lambda c: c.created_at,
            "title_asc": lambda c: normalize_for_search(c.title),
            "title_desc": lambda c: _ReverseStr(normalize_for_search(c.title)),
        }
        # المثبّتة أولًا دائمًا، ثم مفتاح الترتيب، ثم id لكسر التعادل بثبات.
        items.sort(key=lambda c: (not c.pinned, key_funcs[sort](c), c.id))
        return _paginate(items, limit, offset)

    # -- تعديل المحادثة ---------------------------------------------------- #
    def rename_conversation(self, user_id: str, conversation_id: str,
                            title: str) -> Conversation:
        user_id = _validate_user_id(user_id, self._limits)
        clean = _validate_title(title, self._limits)
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            conversation.title = clean
            self._touch(conversation)
            return conversation

    def set_pinned(self, user_id: str, conversation_id: str,
                   pinned: bool) -> Conversation:
        if not isinstance(pinned, bool):
            raise ValidationError("pinned يجب أن يكون bool")
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            conversation.pinned = pinned
            self._touch(conversation)
            return conversation

    def toggle_pinned(self, user_id: str,
                      conversation_id: str) -> Conversation:
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            conversation.pinned = not conversation.pinned
            self._touch(conversation)
            return conversation

    def set_archived(self, user_id: str, conversation_id: str,
                     archived: bool) -> Conversation:
        if not isinstance(archived, bool):
            raise ValidationError("archived يجب أن يكون bool")
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            conversation.archived = archived
            if archived:
                conversation.pinned = False   # المؤرشفة لا تبقى مثبّتة
            self._touch(conversation)
            return conversation

    def delete_conversation(self, user_id: str,
                            conversation_id: str) -> None:
        """حذف نهائي للمحادثة ورسائلها (cascade في المستودع)."""
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            self._repo.delete_conversation(conversation.id)

    def delete_archived_conversations(self, user_id: str) -> int:
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            archived = [c for c in self._repo.list_conversations(user_id)
                        if c.archived]
            for conversation in archived:
                self._repo.delete_conversation(conversation.id)
            return len(archived)

    def duplicate_conversation(self, user_id: str,
                               conversation_id: str) -> Conversation:
        """نسخة كاملة برسائلها ومعرّفات جديدة، غير مثبّتة وغير مؤرشفة."""
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            source = self._owned_conversation(user_id, conversation_id)
            if self._repo.count_conversations(user_id) \
                    >= self._limits.max_conversations_per_user:
                raise LimitExceededError("بلغ المستخدم حد المحادثات الأقصى")
            messages = self._repo.list_messages(source.id)
            now = self._clock()
            suffix = " (نسخة)"
            title = source.title
            if len(title) + len(suffix) > self._limits.max_title_chars:
                title = title[:self._limits.max_title_chars - len(suffix)]
            clone = Conversation(
                id=self._new_id(), user_id=user_id, title=title + suffix,
                created_at=now, updated_at=now,
                metadata=copy.deepcopy(source.metadata))
            self._repo.save_conversation(clone)
            for message in messages:
                copied = replace(message, id=self._new_id(),
                                 conversation_id=clone.id,
                                 metadata=copy.deepcopy(message.metadata))
                self._repo.save_message(copied)
                self._apply_counter_delta(clone, copied, +1)
                clone.last_message_at = copied.created_at
            clone.updated_at = now
            self._repo.save_conversation(clone)
            return clone

    # -- الرسائل ----------------------------------------------------------- #
    def add_message(self, user_id: str, conversation_id: str,
                    role: "Role | str", content: str,
                    metadata: dict[str, Any] | None = None,
                    tool_name: str | None = None) -> Message:
        """إضافة رسالة بأي دور؛ أول رسالة مستخدم تولّد العنوان تلقائيًا."""
        user_id = _validate_user_id(user_id, self._limits)
        clean_role = Role.coerce(role)
        clean_content = _validate_content(content, self._limits)
        clean_metadata = _validate_metadata(metadata, self._limits)
        if tool_name is not None:
            if clean_role is not Role.TOOL:
                raise ValidationError("tool_name لرسائل الأدوات فقط")
            tool_name = _validate_id(tool_name, "tool_name")
            if len(tool_name) > self._limits.max_tool_name_chars:
                raise LimitExceededError("tool_name أطول من الحد المسموح")
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            return self._append_message(conversation, clean_role,
                                        clean_content, clean_metadata,
                                        tool_name)

    def get_messages(self, user_id: str, conversation_id: str, *,
                     limit: int | None = None, offset: int = 0,
                     after_seq: int | None = None,
                     roles: Iterable["Role | str"] | None = None) -> Page:
        """رسائل المحادثة بترتيب seq، مع ترقيم وفلترة أدوار ومؤشر seq."""
        user_id = _validate_user_id(user_id, self._limits)
        limit, offset = _validate_pagination(limit, offset, self._limits)
        if after_seq is not None and (not isinstance(after_seq, int)
                                      or isinstance(after_seq, bool)
                                      or after_seq < 0):
            raise ValidationError("after_seq يجب أن يكون عددًا غير سالب")
        wanted = {Role.coerce(r) for r in roles} if roles is not None else None
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            messages = self._repo.list_messages(conversation.id)
        if after_seq is not None:
            messages = [m for m in messages if m.seq > after_seq]
        if wanted is not None:
            messages = [m for m in messages if m.role in wanted]
        return _paginate(messages, limit, offset)

    def get_message(self, user_id: str, conversation_id: str,
                    message_id: str) -> Message:
        user_id = _validate_user_id(user_id, self._limits)
        message_id = _validate_id(message_id, "message_id")
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            message = self._repo.get_message(message_id)
            if message is None \
                    or message.conversation_id != conversation.id \
                    or message.user_id != user_id:
                raise NotFoundError("الرسالة غير موجودة")
            return message

    def edit_message(self, user_id: str, conversation_id: str,
                     message_id: str, content: str) -> Message:
        """تعديل محتوى رسالة (لا رسائل الأدوات) مع تحديث العدّادات."""
        clean_content = _validate_content(content, self._limits)
        with self._lock:
            message = self.get_message(user_id, conversation_id, message_id)
            if message.role is Role.TOOL:
                raise ValidationError("رسائل الأدوات لا تُعدَّل")
            conversation = self._owned_conversation(
                _validate_user_id(user_id, self._limits), conversation_id)
            self._apply_counter_delta(conversation, message, -1)
            message.content = clean_content
            message.token_estimate = estimate_tokens(clean_content)
            message.edited_at = self._clock()
            self._repo.save_message(message)
            self._apply_counter_delta(conversation, message, +1)
            self._touch(conversation)
            return message

    def delete_message(self, user_id: str, conversation_id: str,
                       message_id: str) -> None:
        with self._lock:
            message = self.get_message(user_id, conversation_id, message_id)
            conversation = self._owned_conversation(
                _validate_user_id(user_id, self._limits), conversation_id)
            self._repo.delete_message(message.id)
            self._apply_counter_delta(conversation, message, -1)
            remaining = self._repo.list_messages(conversation.id)
            conversation.last_message_at = \
                remaining[-1].created_at if remaining else None
            self._touch(conversation)

    def clear_messages(self, user_id: str, conversation_id: str, *,
                       keep_system: bool = True) -> int:
        """مسح رسائل المحادثة مع إبقاء رسائل النظام افتراضيًا."""
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            messages = self._repo.list_messages(conversation.id)
            removed = 0
            for message in messages:
                if keep_system and message.role is Role.SYSTEM:
                    continue
                self._repo.delete_message(message.id)
                self._apply_counter_delta(conversation, message, -1)
                removed += 1
            remaining = self._repo.list_messages(conversation.id)
            conversation.last_message_at = \
                remaining[-1].created_at if remaining else None
            self._touch(conversation)
            return removed

    # -- تجميع السياق ------------------------------------------------------ #
    def build_context(self, user_id: str, conversation_id: str,
                      token_budget: int | None = None, *,
                      include_system: bool = True,
                      max_messages: int | None = None) -> ContextWindow:
        """نافذة سياق داخل ميزانية توكنز تقريبية، بقصّ ذكي:

        1. رسائل النظام محفوظة أولًا (وتُقصّ هي نفسها إن تجاوزت الميزانية).
        2. ثم أحدث الرسائل كلاحقة متصلة من آخر المحادثة، فآخر رسالة
           موجودة دائمًا — مقصوصة المحتوى إن كانت وحدها أكبر من الباقي.
        3. الرسائل الأقدم تُحذف من البداية؛ لا تُعدَّل الرسائل المخزنة.
        """
        user_id = _validate_user_id(user_id, self._limits)
        if token_budget is None:
            token_budget = self._limits.default_context_tokens
        if not isinstance(token_budget, int) \
                or isinstance(token_budget, bool) \
                or not 16 <= token_budget <= self._limits.max_context_tokens:
            raise ValidationError(
                f"token_budget يجب أن يكون بين 16 و{self._limits.max_context_tokens}")
        if max_messages is not None and (not isinstance(max_messages, int)
                                         or isinstance(max_messages, bool)
                                         or max_messages <= 0):
            raise ValidationError("max_messages يجب أن يكون موجبًا")
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            messages = self._repo.list_messages(conversation.id)

        budget = token_budget - CONTEXT_PRIMING_TOKENS
        system = [m for m in messages if m.role is Role.SYSTEM] \
            if include_system else []
        rest = [m for m in messages if m.role is not Role.SYSTEM]
        chosen_system: list[Message] = []
        truncated = False
        for message in system:
            if max_messages is not None and len(chosen_system) >= max_messages:
                truncated = True
                break
            cost = message.token_estimate + MESSAGE_OVERHEAD_TOKENS
            if cost <= budget:
                chosen_system.append(message)
                budget -= cost
            elif budget > MESSAGE_OVERHEAD_TOKENS:
                room = budget - MESSAGE_OVERHEAD_TOKENS
                chosen_system.append(replace(
                    message, content=_truncate_to_tokens(message.content, room),
                    token_estimate=estimate_tokens(
                        _truncate_to_tokens(message.content, room))))
                budget = 0
                truncated = True
            else:
                truncated = True
        chosen_rest: list[Message] = []
        for message in reversed(rest):          # من الأحدث للأقدم
            if max_messages is not None \
                    and len(chosen_system) + len(chosen_rest) >= max_messages:
                truncated = True
                break
            cost = message.token_estimate + MESSAGE_OVERHEAD_TOKENS
            if cost <= budget:
                chosen_rest.append(message)
                budget -= cost
            elif not chosen_rest and budget > MESSAGE_OVERHEAD_TOKENS:
                room = budget - MESSAGE_OVERHEAD_TOKENS
                cut = _truncate_to_tokens(message.content, room)
                chosen_rest.append(replace(
                    message, content=cut, token_estimate=estimate_tokens(cut)))
                budget = 0
                truncated = True
                break
            else:
                truncated = True
                break                            # لاحقة متصلة: لا قفز للأقدم
        chosen_rest.reverse()
        window = chosen_system + chosen_rest
        omitted = len(messages) - len(window)
        total = CONTEXT_PRIMING_TOKENS + sum(
            m.token_estimate + MESSAGE_OVERHEAD_TOKENS for m in window)
        return ContextWindow(messages=window, total_tokens=total,
                             token_budget=token_budget,
                             truncated=truncated or omitted > 0,
                             omitted_count=max(0, omitted))

    # -- البحث ------------------------------------------------------------- #
    def search_messages(self, user_id: str, query: str, *,
                        conversation_id: str | None = None,
                        role: "Role | str | None" = None,
                        limit: int | None = None, offset: int = 0,
                        snippet_chars: int = 60) -> Page:
        """بحث نصي عربي التطبيع في رسائل المستخدم وحده، الأحدث أولًا."""
        user_id = _validate_user_id(user_id, self._limits)
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("نص البحث فارغ")
        if len(query) > 500:
            raise LimitExceededError("نص البحث أطول من 500 حرف")
        limit, offset = _validate_pagination(limit, offset, self._limits)
        if not isinstance(snippet_chars, int) or snippet_chars < 10:
            raise ValidationError("snippet_chars يجب أن يكون 10 على الأقل")
        wanted_role = Role.coerce(role) if role is not None else None
        needle = normalize_for_search(query.strip())
        with self._lock:
            if conversation_id is not None:
                conversations = [self._owned_conversation(user_id,
                                                          conversation_id)]
            else:
                conversations = self._repo.list_conversations(user_id)
            hits: list[SearchHit] = []
            for conversation in conversations:
                for message in self._repo.list_messages(conversation.id):
                    if wanted_role is not None and message.role is not wanted_role:
                        continue
                    normalized, index_map = _normalize_with_map(message.content)
                    pos = normalized.find(needle)
                    if pos < 0:
                        continue
                    start = index_map[pos]
                    end = index_map[min(pos + len(needle) - 1,
                                        len(index_map) - 1)] + 1
                    lo = max(0, start - snippet_chars // 2)
                    hi = min(len(message.content), end + snippet_chars // 2)
                    snippet = message.content[lo:hi].replace("\n", " ")
                    if lo > 0:
                        snippet = _TRUNCATION_MARK + snippet
                    if hi < len(message.content):
                        snippet += _TRUNCATION_MARK
                    hits.append(SearchHit(message, conversation.id,
                                          conversation.title, snippet, start))
        hits.sort(key=lambda h: (-h.message.created_at, -h.message.seq,
                                 h.message.id))
        return _paginate(hits, limit, offset)

    # -- التصدير والعدّادات ------------------------------------------------ #
    def export_dict(self, user_id: str, conversation_id: str, *,
                    include_system: bool = True) -> dict[str, Any]:
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            messages = self._repo.list_messages(conversation.id)
        if not include_system:
            messages = [m for m in messages if m.role is not Role.SYSTEM]
        return {"version": 1, "exported_at": _iso(self._clock()),
                "conversation": conversation.to_dict(),
                "messages": [m.to_dict() for m in messages]}

    def export_json(self, user_id: str, conversation_id: str, *,
                    include_system: bool = True, indent: int = 2) -> str:
        data = self.export_dict(user_id, conversation_id,
                                include_system=include_system)
        return json.dumps(data, ensure_ascii=False, indent=indent)

    def export_markdown(self, user_id: str, conversation_id: str, *,
                        include_system: bool = False) -> str:
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            messages = self._repo.list_messages(conversation.id)
        if not include_system:
            messages = [m for m in messages if m.role is not Role.SYSTEM]
        lines = [f"# {conversation.title}", "",
                 f"- أُنشئت: {_iso(conversation.created_at)}",
                 f"- آخر تحديث: {_iso(conversation.updated_at)}",
                 f"- الرسائل: {len(messages)}", ""]
        for message in messages:
            heading = message.role.label_ar
            if message.role is Role.TOOL and message.tool_name:
                heading += f": {message.tool_name}"
            lines += [f"## {heading}", "", message.content, ""]
        return "\n".join(lines).rstrip() + "\n"

    def stats(self, user_id: str) -> UserStats:
        """عدّادات المستخدم: محادثات/رسائل/توكنز مقسمة بالأدوار."""
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            conversations = self._repo.list_conversations(user_id)
        role_counts: dict[str, int] = {}
        for conversation in conversations:
            for role, count in conversation.role_counts.items():
                role_counts[role] = role_counts.get(role, 0) + count
        return UserStats(
            user_id=user_id, conversations=len(conversations),
            active=sum(1 for c in conversations if not c.archived),
            archived=sum(1 for c in conversations if c.archived),
            pinned=sum(1 for c in conversations if c.pinned),
            messages=sum(c.message_count for c in conversations),
            total_tokens=sum(c.total_tokens for c in conversations),
            role_counts=role_counts)

    def recount(self, user_id: str, conversation_id: str) -> Conversation:
        """إعادة حساب عدّادات محادثة من رسائلها الفعلية (إصلاح/تحقق)."""
        user_id = _validate_user_id(user_id, self._limits)
        with self._lock:
            conversation = self._owned_conversation(user_id, conversation_id)
            messages = self._repo.list_messages(conversation.id)
            conversation.message_count = len(messages)
            conversation.total_tokens = sum(m.token_estimate for m in messages)
            conversation.role_counts = {}
            for message in messages:
                role = message.role.value
                conversation.role_counts[role] = \
                    conversation.role_counts.get(role, 0) + 1
            conversation.last_message_at = \
                messages[-1].created_at if messages else None
            self._repo.save_conversation(conversation)
            return conversation


class _ReverseStr(str):
    """نص بترتيب معكوس لفرز العناوين تنازليًا مع بقاء المثبّتة أولًا."""

    def __lt__(self, other: object) -> bool:
        return str(self) > str(other)
