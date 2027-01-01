"""مزود ذكاء متوافق مع OpenAI بمكتبة Python القياسية فقط.

المفتاح من البيئة فقط ولا يظهر في أخطاء أو سجلات، والنقل قابل للحقن
للاختبار دون شبكة، و``MockProvider`` حتمي يرد بالعربية محليًا.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import logging
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger("cra.provider")

_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
_RETRYABLE_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/=]+")
_KEY_LIKE_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b")

def redact_secrets(text: object, secret: str | None = None) -> str:
    """إخفاء أي مفتاح محتمل من نص قبل عرضه أو تسجيله."""
    cleaned = "" if text is None else str(text)
    if secret:
        cleaned = cleaned.replace(secret, "[محجوب]")
    cleaned = _BEARER_RE.sub("Bearer [محجوب]", cleaned)
    return _KEY_LIKE_RE.sub("[محجوب]", cleaned)

class ProviderError(Exception):
    """خطأ عام من المزود، ورسالته آمنة للعرض على المستخدم."""

    def __init__(self, message: str, *, secret: str | None = None) -> None:
        super().__init__(redact_secrets(message, secret))

class ProviderConfigError(ProviderError):
    """إعداد ناقص أو غير صالح (مثل غياب المفتاح عند طلب الوضع الصارم)."""

class ProviderTimeoutError(ProviderError):
    """انتهت مهلة الاتصال بالمزود."""

class ProviderResponseError(ProviderError):
    """رد المزود بصيغة غير متوقعة لا يمكن تفسيرها."""

class StreamParseError(ProviderResponseError):
    """تعذّر تفسير حدث في بث SSE."""

class ProviderHTTPError(ProviderError):
    """رد HTTP غير ناجح من المزود."""

    def __init__(
        self, status: int, message: str, *, retry_after: float | None = None, secret: str | None = None
    ) -> None:
        self.status = status
        self.retry_after = retry_after
        super().__init__(f"خطأ من مزود الذكاء (HTTP {status}): {message}", secret=secret)

    @property
    def retryable(self) -> bool:
        return self.status in _RETRYABLE_STATUSES

@dataclass(frozen=True)
class Message:
    """رسالة محادثة واحدة."""

    role: str
    content: str
    name: str | None = None
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(f"دور رسالة غير مدعوم: {self.role!r}")
        if not isinstance(self.content, str):
            raise TypeError("محتوى الرسالة يجب أن يكون نصًا")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            payload["name"] = self.name
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        return payload

    @classmethod
    def from_any(cls, value: "Message | Mapping[str, Any]") -> "Message":
        if isinstance(value, Message):
            return value
        if isinstance(value, Mapping):
            content = value.get("content", "")
            if isinstance(content, list):  # أجزاء محتوى متعددة: نجمع النصية منها
                content = "".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, Mapping) and part.get("type") in (None, "text")
                )
            return cls(
                role=str(value.get("role", "user")),
                content=str(content),
                name=value.get("name"),
                tool_call_id=value.get("tool_call_id"),
            )
        raise TypeError("الرسالة يجب أن تكون Message أو قاموسًا")

@dataclass(frozen=True)
class Usage:
    """استهلاك التوكنز لطلب واحد."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def __post_init__(self) -> None:
        total = self.total_tokens or (self.prompt_tokens + self.completion_tokens)
        object.__setattr__(self, "total_tokens", max(0, total))
        object.__setattr__(self, "prompt_tokens", max(0, self.prompt_tokens))
        object.__setattr__(self, "completion_tokens", max(0, self.completion_tokens))

    @classmethod
    def from_payload(cls, payload: Any) -> "Usage | None":
        if not isinstance(payload, Mapping):
            return None
        try:
            return cls(
                prompt_tokens=int(payload.get("prompt_tokens", 0) or 0),
                completion_tokens=int(payload.get("completion_tokens", 0) or 0),
                total_tokens=int(payload.get("total_tokens", 0) or 0),
            )
        except (TypeError, ValueError):
            return None

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
        }

@dataclass(frozen=True)
class ChatResult:
    """نتيجة طلب محادثة مكتمل (غير متدفق)."""

    content: str
    model: str
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None
    response_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "model": self.model,
            "usage": self.usage.to_dict(),
            "finish_reason": self.finish_reason,
            "response_id": self.response_id,
        }

@dataclass(frozen=True)
class StreamChunk:
    """قطعة واحدة من بث الرد."""

    delta: str = ""
    model: str | None = None
    finish_reason: str | None = None
    usage: Usage | None = None
    response_id: str | None = None

    @property
    def done(self) -> bool:
        return self.finish_reason is not None

@dataclass(frozen=True)
class SSEEvent:
    """حدث Server-Sent Events واحد بعد تجميع أسطره."""

    data: str
    event: str = "message"
    event_id: str | None = None
    retry: int | None = None

_ARABIC_RE = re.compile("[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_WORD_RE = re.compile(r"\S+")

def estimate_tokens(text: str) -> int:
    """تقدير توكنز نص عربي/لاتيني مختلط؛ تقريب لا يطابق مُجزّئ نموذج بعينه."""
    if not text:
        return 0
    total = 0.0
    for word in _WORD_RE.findall(text):
        arabic = len(_ARABIC_RE.findall(word))
        total += arabic / 2.2 + (len(word) - arabic) / 4.0 + 0.35
    total += sum(1 for c in text if c in ".,!?؟،؛:()[]{}<>") * 0.25
    return max(1, math.ceil(total))

def count_messages_tokens(messages: Sequence[Message]) -> int:
    """تقدير توكنز رسائل شاملًا كلفة تأطير كل رسالة."""
    return sum(4 + estimate_tokens(m.content) for m in messages) + 2

def _coerce_messages(messages: Sequence[Message | Mapping[str, Any]]) -> list[Message]:
    coerced = [Message.from_any(m) for m in messages]
    if not coerced:
        raise ValueError("لا يمكن إرسال محادثة بلا رسائل")
    return coerced

@dataclass(frozen=True)
class ProviderConfig:
    """إعدادات المزود. المفتاح لا يظهر في ``repr`` أبدًا."""

    api_key: str | None = field(default=None, repr=False)
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_base_delay: float = 0.5
    retry_max_delay: float = 20.0
    mock: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        if not self.base_url.startswith(("https://", "http://")):
            raise ProviderConfigError("عنوان المزود يجب أن يبدأ بـ http:// أو https://")
        if self.timeout_seconds <= 0:
            raise ProviderConfigError("المهلة يجب أن تكون أكبر من صفر")
        if self.max_retries < 0:
            raise ProviderConfigError("عدد إعادة المحاولات لا يمكن أن يكون سالبًا")
        if not self.model.strip():
            raise ProviderConfigError("اسم النموذج فارغ")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, *, require_key: bool = False) -> "ProviderConfig":
        """القراءة من البيئة: CRA_AI_* أولًا ثم OPENAI_* كبديل معروف."""
        source = os.environ if env is None else env

        def pick(*names: str) -> str | None:
            for name in names:
                value = source.get(name)
                if value is not None and str(value).strip():
                    return str(value).strip()
            return None

        api_key = pick("CRA_AI_API_KEY", "OPENAI_API_KEY")
        mock_value = (pick("CRA_AI_MOCK") or "").lower()
        mock = mock_value in {"1", "true", "yes", "on"}
        if require_key and not api_key and not mock:
            raise ProviderConfigError(
                "مفتاح الذكاء غير موجود في البيئة؛ ضعه في CRA_AI_API_KEY "
                "أو فعّل CRA_AI_MOCK=1 للتجربة المحلية"
            )

        def number(name: str, default: float) -> float:
            raw = pick(name)
            if raw is None:
                return default
            try:
                return float(raw)
            except ValueError:
                raise ProviderConfigError(f"قيمة {name} ليست رقمًا صالحًا") from None

        return cls(
            api_key=api_key,
            base_url=pick("CRA_AI_BASE_URL", "OPENAI_BASE_URL") or "https://api.openai.com/v1",
            model=pick("CRA_AI_MODEL", "OPENAI_MODEL") or "gpt-4o-mini",
            timeout_seconds=number("CRA_AI_TIMEOUT_SECONDS", 60.0),
            max_retries=int(number("CRA_AI_MAX_RETRIES", 3)),
            mock=mock,
        )

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)

    def safe_summary(self) -> dict[str, Any]:
        """ملخص قابل للعرض/التسجيل دون أي سر."""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "mock": self.mock,
            "has_key": self.has_key,
        }

@dataclass
class TransportResponse:
    """رد النقل: جسم كامل أو قطع متدفقة عند البث."""

    status: int
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""
    chunks: Iterable[bytes] | None = None

    def header(self, name: str) -> str | None:
        wanted = name.lower()
        for key, value in self.headers.items():
            if key.lower() == wanted:
                return value
        return None

    def iter_bytes(self) -> Iterator[bytes]:
        if self.chunks is not None:
            yield from self.chunks
        elif self.body:
            yield self.body

    def read_all(self) -> bytes:
        if self.chunks is None:
            return self.body
        return b"".join(self.iter_bytes())

@runtime_checkable
class Transport(Protocol):
    """أي كائن ينفّذ طلب HTTP واحدًا؛ يُحقن في الاختبارات بدل الشبكة."""

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout: float
    ) -> TransportResponse: ...

class UrllibTransport:
    """النقل الافتراضي بمكتبة urllib القياسية."""

    def __init__(self, *, user_agent: str = "cra-assistant/1.0") -> None:
        self.user_agent = user_agent

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout: float
    ) -> TransportResponse:
        request = urllib.request.Request(url, data=body or None, method=method)
        for name, value in headers.items():
            request.add_header(name, value)
        request.add_header("User-Agent", self.user_agent)
        try:
            response = urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            # خطأ HTTP ردّ مشروع من المزود؛ نمرّره للمزود ليقرر إعادة المحاولة.
            return TransportResponse(
                status=error.code,
                headers=dict(error.headers.items()) if error.headers else {},
                body=error.read() if error.fp else b"",
            )
        except (TimeoutError, urllib.error.URLError) as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
                raise ProviderTimeoutError("انتهت مهلة الاتصال بمزود الذكاء") from None
            raise ProviderError(f"تعذّر الاتصال بمزود الذكاء: {reason}") from None

        def generate() -> Iterator[bytes]:
            try:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    yield chunk
            except (TimeoutError, OSError):
                raise ProviderTimeoutError("انقطع بث الرد أو انتهت مهلته") from None
            finally:
                response.close()

        return TransportResponse(
            status=response.status, headers=dict(response.headers.items()), chunks=generate()
        )

def parse_sse_events(source: Iterable[bytes | str]) -> Iterator[SSEEvent]:
    """تفسير أحداث SSE من قطع قد تنقطع في أي موضع، حتى داخل حرف عربي.

    يدعم: تعليقات ``:``، حقول ``data`` متعددة الأسطر، ``event`` و``id``
    و``retry``، ونهايات أسطر ``\\n`` و``\\r\\n``.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buffer = ""
    data_lines: list[str] = []
    event_name = "message"
    event_id: str | None = None
    retry: int | None = None

    def flush() -> SSEEvent | None:
        nonlocal data_lines, event_name, retry
        if not data_lines:
            event_name, retry = "message", None
            return None
        event = SSEEvent(data="\n".join(data_lines), event=event_name, event_id=event_id, retry=retry)
        data_lines, event_name, retry = [], "message", None
        return event

    def handle_line(line: str) -> SSEEvent | None:
        nonlocal event_name, event_id, retry
        if line == "":
            return flush()
        if line.startswith(":"):
            return None  # تعليق / نبضة إبقاء اتصال
        field_name, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field_name == "data":
            data_lines.append(value)
        elif field_name == "event":
            event_name = value or "message"
        elif field_name == "id" and "\x00" not in value:
            event_id = value
        elif field_name == "retry":
            try:
                retry = int(value)
            except ValueError:
                retry = None
        return None

    for piece in source:
        buffer += decoder.decode(piece) if isinstance(piece, (bytes, bytearray)) else str(piece)
        while True:
            newline = buffer.find("\n")
            if newline < 0:
                break
            line, buffer = buffer[:newline].rstrip("\r"), buffer[newline + 1 :]
            event = handle_line(line)
            if event is not None:
                yield event
    buffer += decoder.decode(b"", final=True)
    if buffer:
        event = handle_line(buffer.rstrip("\r"))
        if event is not None:
            yield event
    event = flush()
    if event is not None:
        yield event

def _error_message_from_body(body: bytes, secret: str | None) -> str:
    """استخراج رسالة خطأ مقروءة من جسم الرد دون تسريب أي سر."""
    text = body.decode("utf-8", errors="replace").strip()
    if not text:
        return "رد فارغ من المزود"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return redact_secrets(text[:300], secret)
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping) and error.get("message"):
            return redact_secrets(str(error["message"])[:300], secret)
        if isinstance(error, str):
            return redact_secrets(error[:300], secret)
        if payload.get("message"):
            return redact_secrets(str(payload["message"])[:300], secret)
    return redact_secrets(text[:300], secret)

def _retry_after_seconds(response: TransportResponse) -> float | None:
    raw = response.header("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None  # صيغة تاريخ HTTP غير مدعومة هنا؛ نرجع للتراجع الأسي

SleepFn = Callable[[float], None]

class OpenAICompatibleProvider:
    """عميل محادثة لأي خدمة تتكلم واجهة ``/chat/completions``."""

    name = "openai-compatible"

    def __init__(
        self,
        config: ProviderConfig | None = None,
        *,
        transport: Transport | None = None,
        sleep: SleepFn = time.sleep,
        random_source: random.Random | None = None,
    ) -> None:
        self.config = config or ProviderConfig.from_env()
        self.transport: Transport = transport or UrllibTransport()
        self._sleep = sleep
        self._random = random_source or random.Random()

    # -- بناء الطلب ---------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        if not self.config.api_key:
            raise ProviderConfigError(
                "مفتاح الذكاء غير موجود؛ ضعه في متغير البيئة CRA_AI_API_KEY "
                "أو استخدم المزود التجريبي المحلي"
            )
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        return headers

    def _payload(self, messages: list[Message], *, stream: bool, model: str | None, temperature: float | None, max_tokens: int | None, tools: Sequence[Mapping[str, Any]] | None, extra: Mapping[str, Any] | None,) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or self.config.model,
            "messages": [message.to_payload() for message in messages],
            "stream": stream,
        }
        if temperature is not None:
            if not 0.0 <= temperature <= 2.0:
                raise ValueError("الحرارة يجب أن تكون بين 0 و2")
            payload["temperature"] = temperature
        if max_tokens is not None:
            if max_tokens <= 0:
                raise ValueError("الحد الأقصى للتوكنز يجب أن يكون أكبر من صفر")
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = [dict(tool) for tool in tools]
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if extra:
            for key, value in extra.items():
                if key not in {"model", "messages", "stream"}:
                    payload[key] = value
        return payload

    # -- إعادة المحاولة ------------------------------------------------------
    def _delay_for(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.config.retry_max_delay)
        backoff = self.config.retry_base_delay * (2**attempt)
        jitter = self._random.uniform(0, backoff * 0.25)
        return min(backoff + jitter, self.config.retry_max_delay)

    def _send(self, payload: Mapping[str, Any]) -> TransportResponse:
        """إرسال مع إعادة محاولة للأخطاء العابرة فقط، ومهلة لكل محاولة."""
        url = f"{self.config.base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = self._headers()
        last_error: ProviderError | None = None

        for attempt in range(self.config.max_retries + 1):
            try:
                response = self.transport("POST", url, headers, body, self.config.timeout_seconds)
            except ProviderTimeoutError as error:
                last_error = error
                retry_after = None
            except ProviderError:
                raise
            except (TimeoutError, OSError) as error:
                last_error = ProviderTimeoutError(
                    "انتهت مهلة الاتصال بمزود الذكاء", secret=self.config.api_key
                )
                retry_after = None
                logger.warning("محاولة %s: مهلة اتصال (%s)", attempt + 1, type(error).__name__)
            else:
                if 200 <= response.status < 300:
                    return response
                error_body = response.read_all()
                http_error = ProviderHTTPError(
                    response.status,
                    _error_message_from_body(error_body, self.config.api_key),
                    retry_after=_retry_after_seconds(response),
                    secret=self.config.api_key,
                )
                if not http_error.retryable:
                    raise http_error
                last_error, retry_after = http_error, http_error.retry_after

            if attempt >= self.config.max_retries:
                break
            delay = self._delay_for(attempt, retry_after)
            logger.warning(
                "إعادة محاولة %s/%s بعد %.2f ثانية (النموذج %s)",
                attempt + 1,
                self.config.max_retries,
                delay,
                payload.get("model"),
            )
            self._sleep(delay)

        assert last_error is not None
        raise last_error

    # -- طلب مكتمل -----------------------------------------------------------
    def complete(self, messages: Sequence[Message | Mapping[str, Any]], *, model: str | None = None, temperature: float | None = None, max_tokens: int | None = None, tools: Sequence[Mapping[str, Any]] | None = None, extra: Mapping[str, Any] | None = None,) -> ChatResult:
        coerced = _coerce_messages(messages)
        payload = self._payload(
            coerced,
            stream=False,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            extra=extra,
        )
        response = self._send(payload)
        raw = response.read_all()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ProviderResponseError("رد المزود ليس JSON صالحًا", secret=self.config.api_key) from None
        return self._result_from_payload(data, coerced, payload["model"])

    def _result_from_payload(self, data: Any, messages: list[Message], requested_model: str) -> ChatResult:
        if not isinstance(data, Mapping):
            raise ProviderResponseError("رد المزود ليس كائنًا", secret=self.config.api_key)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError("رد المزود بلا اختيارات (choices)", secret=self.config.api_key)
        choice = choices[0] if isinstance(choices[0], Mapping) else {}
        message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, Mapping))
        content = str(content)
        usage = Usage.from_payload(data.get("usage")) or Usage(
            prompt_tokens=count_messages_tokens(messages),
            completion_tokens=estimate_tokens(content),
            estimated=True,
        )
        return ChatResult(
            content=content,
            model=str(data.get("model") or requested_model),
            usage=usage,
            finish_reason=choice.get("finish_reason"),
            response_id=str(data["id"]) if data.get("id") else None,
        )

    # -- بث متدفق ------------------------------------------------------------
    def stream(self, messages: Sequence[Message | Mapping[str, Any]], *, model: str | None = None, temperature: float | None = None, max_tokens: int | None = None, tools: Sequence[Mapping[str, Any]] | None = None, extra: Mapping[str, Any] | None = None,) -> Iterator[StreamChunk]:
        coerced = _coerce_messages(messages)
        payload = self._payload(
            coerced,
            stream=True,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            extra=extra,
        )
        response = self._send(payload)
        collected: list[str] = []
        saw_usage: Usage | None = None
        finished = False

        for event in parse_sse_events(response.iter_bytes()):
            data = event.data.strip()
            if not data:
                continue
            if data == "[DONE]":
                break
            try:
                parsed = json.loads(data)
            except json.JSONDecodeError:
                raise StreamParseError("وصل حدث بث غير صالح من المزود", secret=self.config.api_key) from None
            chunk = self._chunk_from_payload(parsed, payload["model"])
            if chunk.delta:
                collected.append(chunk.delta)
            if chunk.usage is not None:
                saw_usage = chunk.usage
            if chunk.finish_reason is not None:
                finished = True
            if chunk.delta or chunk.finish_reason or chunk.usage:
                yield chunk

        if saw_usage is None and collected:
            # مزود لم يرسل usage في البث: نقدّره ونعلّمه كتقدير صريح.
            yield StreamChunk(
                model=payload["model"],
                finish_reason=None if finished else "stop",
                usage=Usage(
                    prompt_tokens=count_messages_tokens(coerced),
                    completion_tokens=estimate_tokens("".join(collected)),
                    estimated=True,
                ),
            )

    def _chunk_from_payload(self, data: Any, requested_model: str) -> StreamChunk:
        if not isinstance(data, Mapping):
            raise StreamParseError("حدث البث ليس كائنًا", secret=self.config.api_key)
        if isinstance(data.get("error"), Mapping):
            raise ProviderResponseError(
                _error_message_from_body(json.dumps(data).encode("utf-8"), self.config.api_key),
                secret=self.config.api_key,
            )
        choices = data.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], Mapping) else {}
        delta = choice.get("delta") if isinstance(choice.get("delta"), Mapping) else {}
        content = delta.get("content") or ""
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, Mapping))
        return StreamChunk(
            delta=str(content),
            model=str(data.get("model") or requested_model),
            finish_reason=choice.get("finish_reason"),
            usage=Usage.from_payload(data.get("usage")),
            response_id=str(data["id"]) if data.get("id") else None,
        )

    def health(self) -> dict[str, Any]:
        """حالة آمنة للعرض في الواجهة دون أي سر."""
        return {"provider": self.name, **self.config.safe_summary()}

_MOCK_RULES = (
    (('السلام عليكم', 'سلام عليكم'), 'وعليكم السلام ورحمة الله وبركاته، أهلًا بيك. أنا مساعدك التجريبي المحلي، اكتب لي طلبك وأنا أرد عليك على طول.'),
    (('مرحب', 'أهلا', 'اهلا', 'هاي', 'صباح الخير', 'مساء الخير'), 'أهلًا وسهلًا بيك! أنا شغال دلوقتي في الوضع التجريبي المحلي من غير أي مفتاح أو اتصال خارجي. جرّب تسألني أي سؤال.'),
    (('مين انت', 'من أنت', 'انت مين', 'عرّف نفسك', 'عرف نفسك'), 'أنا مساعد ذكاء اصطناعي أصلي، ودي نسختي التجريبية المحلية: ردودي ثابتة ومحسوبة على جهازك، ولما يتوصل مزود حقيقي بمفتاح من البيئة هرد بذكاء كامل.'),
    (('شكرا', 'شكرًا', 'متشكر'), 'العفو، تحت أمرك في أي وقت. لو محتاج حاجة تانية اكتبها وأنا معاك.'),
    (('اختبار', 'تجربة', 'بتشتغل', 'شغال'), 'أيوه، شغال تمام. دي رسالة تأكيد من المزود التجريبي المحلي: البث والرد وعدّ التوكنز كلهم بيشتغلوا من غير شبكة.'),
    (('نكتة', 'ضحكني', 'اضحك'), 'مرة واحد اشترى ساعة ضد المية، لبسها ونزل يستحمى... الساعة فضلت شغالة، بس هو اللي اتأخر عن الشغل.'),
    (('الطقس', 'الجو'), 'في الوضع التجريبي ما أقدرش أعرف طقس النهارده فعليًا، لكن أقدر أقولك إن الرد ده محلي وحتمي. وصّل مزودًا حقيقيًا أو خدمة طقس عشان إجابة حية.'),
    (('الساعة', 'الوقت', 'كام الساعة'), 'الوضع التجريبي ما بيقراش ساعة جهازك هنا، بص على ساعة موبايلك. أنا موجود لأي سؤال تاني.'),
    (('مع السلامة', 'باي', 'إلى اللقاء'), 'مع السلامة، نورت. ارجع أي وقت وأنا موجود.'),
    (('ساعدني', 'مساعدة', 'تقدر تعمل ايه', 'تقدر تعمل إيه'), 'أقدر أكلمك بالعربي، ألخّص كلامك، وأجرب معاك الواجهة والبث وبطاقات الموافقة. في الوضع الحقيقي هقدر أبحث وأكتب وأساعدك في شغلك اليومي.'),
)

class MockProvider:
    """مزود محلي حتمي: نفس المدخل يعطي نفس الرد دائمًا، بالعربية.

    مفيد للاختبارات ولتجربة الواجهة قبل وضع أي مفتاح حقيقي.
    """

    name = "mock"
    model = "cra-mock-ar"

    def __init__(self, *, chunk_words: int = 3) -> None:
        if chunk_words <= 0:
            raise ValueError("حجم قطعة البث يجب أن يكون أكبر من صفر")
        self.chunk_words = chunk_words

    def _reply(self, messages: list[Message]) -> str:
        last_user = next((m.content.strip() for m in reversed(messages) if m.role == "user"), "")
        lowered = last_user.lower()
        for keywords, reply in _MOCK_RULES:
            if any(keyword in lowered for keyword in keywords):
                return reply
        if not last_user:
            return "اكتب لي رسالة وأنا أرد عليك. أنا في الوضع التجريبي المحلي دلوقتي."
        if last_user.endswith(("؟", "?")):
            digest = hashlib.sha256(last_user.encode("utf-8")).hexdigest()
            openings = (
                "سؤال حلو. في الوضع التجريبي إجابتي محدودة، لكن فهمت إنك بتسأل عن",
                "وصلني سؤالك عن",
                "تمام، خليني أجاوبك على قد الوضع التجريبي بخصوص",
            )
            opening = openings[int(digest[:2], 16) % len(openings)]
            topic = last_user.rstrip("؟? ").strip()
            return (
                f"{opening} «{topic}». دي إجابة محلية ثابتة للتجربة، "
                "ولما يتوصل المزود الحقيقي هتكون الإجابة كاملة ومفصلة."
            )
        summary = last_user if len(last_user) <= 140 else last_user[:137].rstrip() + "…"
        return (
            f"تمام، وصلتني رسالتك: «{summary}». أنا شغال في الوضع التجريبي "
            "المحلي، فده رد ثابت للتجربة. اكتب «مساعدة» لو عايز تعرف أقدر أعمل إيه."
        )

    def _usage(self, messages: list[Message], content: str) -> Usage:
        return Usage(
            prompt_tokens=count_messages_tokens(messages),
            completion_tokens=estimate_tokens(content),
            estimated=True,
        )

    def complete(self, messages: Sequence[Message | Mapping[str, Any]], *, model: str | None = None, temperature: float | None = None, max_tokens: int | None = None, tools: Sequence[Mapping[str, Any]] | None = None, extra: Mapping[str, Any] | None = None,) -> ChatResult:
        del temperature, tools, extra  # التجريبي يتجاهلها عمدًا ليبقى حتميًا
        coerced = _coerce_messages(messages)
        content = self._reply(coerced)
        if max_tokens is not None:
            if max_tokens <= 0:
                raise ValueError("الحد الأقصى للتوكنز يجب أن يكون أكبر من صفر")
            words = content.split(" ")
            content = " ".join(words[: max(1, max_tokens)])
        return ChatResult(
            content=content,
            model=model or self.model,
            usage=self._usage(coerced, content),
            finish_reason="stop",
            response_id="mock-" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:12],
        )

    def stream(self, messages: Sequence[Message | Mapping[str, Any]], *, model: str | None = None, temperature: float | None = None, max_tokens: int | None = None, tools: Sequence[Mapping[str, Any]] | None = None, extra: Mapping[str, Any] | None = None,) -> Iterator[StreamChunk]:
        result = self.complete(
            messages, model=model, temperature=temperature, max_tokens=max_tokens, tools=tools, extra=extra
        )
        words = result.content.split(" ")
        for start in range(0, len(words), self.chunk_words):
            piece = " ".join(words[start : start + self.chunk_words])
            if start + self.chunk_words < len(words):
                piece += " "
            yield StreamChunk(delta=piece, model=result.model, response_id=result.response_id)
        yield StreamChunk(
            model=result.model, finish_reason="stop", usage=result.usage, response_id=result.response_id
        )

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "mock": True,
            "has_key": False,
            "base_url": None,
            "timeout_seconds": None,
            "max_retries": 0,
        }

Provider = OpenAICompatibleProvider | MockProvider

def create_provider(
    config: ProviderConfig | None = None,
    *,
    env: Mapping[str, str] | None = None,
    transport: Transport | None = None,
    require_key: bool = False,
) -> Provider:
    """اختيار المزود: تجريبي عند الطلب أو غياب المفتاح، وحقيقي عند وجوده.

    غياب المفتاح لا يكسر التجربة المحلية إلا إذا طُلب ``require_key`` صراحة.
    """
    resolved = config or ProviderConfig.from_env(env, require_key=require_key)
    if resolved.mock or not resolved.has_key:
        if require_key and not resolved.mock:
            raise ProviderConfigError("مفتاح الذكاء غير موجود في البيئة؛ ضعه في CRA_AI_API_KEY")
        logger.info("تشغيل المزود التجريبي المحلي (بدون مفتاح أو بطلب صريح)")
        return MockProvider()
    logger.info("تشغيل مزود الذكاء الحقيقي: %s", resolved.safe_summary())
    return OpenAICompatibleProvider(resolved, transport=transport)
