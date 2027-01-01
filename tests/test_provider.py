"""اختبارات مزود الذكاء: كلها محلية، بلا شبكة وبلا مفاتيح حقيقية."""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cra.provider import (  # noqa: E402
    Message,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderConfig,
    ProviderConfigError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
    StreamParseError,
    TransportResponse,
    count_messages_tokens,
    create_provider,
    estimate_tokens,
    parse_sse_events,
    redact_secrets,
)

FAKE_KEY = "sk-testFAKEkey1234567890"

class FakeTransport:
    """نقل مزيف يسجل الطلبات ويعيد ردودًا مجهزة بالترتيب."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append(
            {"method": method, "url": url, "headers": dict(headers), "body": body, "timeout": timeout}
        )
        if not self.responses:
            raise AssertionError("النقل المزيف استُدعي أكثر من الردود المجهزة")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

def json_response(payload, status=200, headers=None):
    return TransportResponse(
        status=status,
        headers=headers or {"Content-Type": "application/json"},
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    )

def ok_payload(content="أهلًا بيك، أنا جاهز."):
    return {
        "id": "chatcmpl-test",
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }

def make_provider(transport, **config_kwargs):
    config = ProviderConfig(
        api_key=FAKE_KEY,
        base_url="https://example.invalid/v1",
        model="test-model",
        timeout_seconds=5,
        max_retries=2,
        retry_base_delay=0.01,
        **config_kwargs,
    )
    delays = []
    provider = OpenAICompatibleProvider(
        config, transport=transport, sleep=delays.append, random_source=random.Random(7)
    )
    return provider, delays

class ConfigTests(unittest.TestCase):
    def test_key_comes_from_env_only(self):
        config = ProviderConfig.from_env({"CRA_AI_API_KEY": FAKE_KEY})
        self.assertTrue(config.has_key)
        self.assertEqual(config.model, "gpt-4o-mini")

    def test_openai_env_fallback_and_overrides(self):
        config = ProviderConfig.from_env(
            {
                "OPENAI_API_KEY": FAKE_KEY,
                "CRA_AI_MODEL": "نموذج-خاص",
                "CRA_AI_BASE_URL": "https://example.invalid/v1/",
                "CRA_AI_TIMEOUT_SECONDS": "12.5",
                "CRA_AI_MAX_RETRIES": "4",
            }
        )
        self.assertEqual(config.model, "نموذج-خاص")
        self.assertEqual(config.base_url, "https://example.invalid/v1")
        self.assertEqual(config.timeout_seconds, 12.5)
        self.assertEqual(config.max_retries, 4)

    def test_missing_key_strict_mode_raises(self):
        with self.assertRaises(ProviderConfigError):
            ProviderConfig.from_env({}, require_key=True)

    def test_missing_key_without_strict_mode_is_allowed(self):
        config = ProviderConfig.from_env({})
        self.assertFalse(config.has_key)

    def test_bad_numeric_env_raises_config_error(self):
        with self.assertRaises(ProviderConfigError):
            ProviderConfig.from_env({"CRA_AI_TIMEOUT_SECONDS": "قريبًا"})

    def test_key_never_in_repr_or_summary(self):
        config = ProviderConfig(api_key=FAKE_KEY)
        self.assertNotIn(FAKE_KEY, repr(config))
        self.assertNotIn(FAKE_KEY, json.dumps(config.safe_summary()))
        self.assertTrue(config.safe_summary()["has_key"])

    def test_invalid_base_url_rejected(self):
        with self.assertRaises(ProviderConfigError):
            ProviderConfig(api_key=FAKE_KEY, base_url="ftp://example.invalid")

class RedactionTests(unittest.TestCase):
    def test_redacts_exact_secret_bearer_and_key_like(self):
        text = f"فشل مع {FAKE_KEY} و Bearer abc.def-123 و sk-abcdefgh12345678"
        cleaned = redact_secrets(text, FAKE_KEY)
        self.assertNotIn(FAKE_KEY, cleaned)
        self.assertNotIn("abc.def-123", cleaned)
        self.assertNotIn("sk-abcdefgh12345678", cleaned)
        self.assertIn("[محجوب]", cleaned)

class TokenTests(unittest.TestCase):
    def test_empty_text_is_zero(self):
        self.assertEqual(estimate_tokens(""), 0)

    def test_arabic_and_latin_counted(self):
        self.assertGreater(estimate_tokens("مرحبًا بالعالم اليوم"), 0)
        self.assertGreater(estimate_tokens("كلمة " * 40), estimate_tokens("كلمة واحدة"))

    def test_messages_include_framing(self):
        messages = [Message("system", "أنت مساعد"), Message("user", "مرحبًا")]
        self.assertGreater(
            count_messages_tokens(messages), estimate_tokens("أنت مساعد") + estimate_tokens("مرحبًا")
        )

class CompleteTests(unittest.TestCase):
    def test_complete_success_payload_and_headers(self):
        transport = FakeTransport([json_response(ok_payload())])
        provider, _ = make_provider(transport)
        result = provider.complete([{"role": "user", "content": "مرحبًا"}], temperature=0.2, max_tokens=50)
        self.assertEqual(result.content, "أهلًا بيك، أنا جاهز.")
        self.assertEqual(result.usage.total_tokens, 18)
        self.assertFalse(result.usage.estimated)
        call = transport.calls[0]
        self.assertEqual(call["url"], "https://example.invalid/v1/chat/completions")
        self.assertEqual(call["headers"]["Authorization"], f"Bearer {FAKE_KEY}")
        self.assertEqual(call["timeout"], 5)
        sent = json.loads(call["body"].decode("utf-8"))
        self.assertEqual(sent["model"], "test-model")
        self.assertFalse(sent["stream"])
        self.assertEqual(sent["temperature"], 0.2)
        self.assertEqual(sent["messages"][0]["content"], "مرحبًا")

    def test_usage_estimated_when_provider_omits_it(self):
        payload = ok_payload("رد قصير")
        del payload["usage"]
        provider, _ = make_provider(FakeTransport([json_response(payload)]))
        result = provider.complete([Message("user", "سؤال طويل شوية هنا")])
        self.assertTrue(result.usage.estimated)
        self.assertGreater(result.usage.prompt_tokens, 0)
        self.assertEqual(
            result.usage.total_tokens, result.usage.prompt_tokens + result.usage.completion_tokens
        )

    def test_empty_messages_rejected_before_network(self):
        transport = FakeTransport([])
        provider, _ = make_provider(transport)
        with self.assertRaises(ValueError):
            provider.complete([])
        self.assertEqual(transport.calls, [])

    def test_invalid_role_rejected(self):
        with self.assertRaises(ValueError):
            Message("مدير", "مرحبًا")

    def test_missing_key_blocks_real_provider_without_network(self):
        transport = FakeTransport([])
        provider = OpenAICompatibleProvider(ProviderConfig(api_key=None), transport=transport)
        with self.assertRaises(ProviderConfigError) as caught:
            provider.complete([Message("user", "مرحبًا")])
        self.assertNotIn(FAKE_KEY, str(caught.exception))
        self.assertEqual(transport.calls, [])

    def test_malformed_json_is_response_error_without_key(self):
        provider, _ = make_provider(
            FakeTransport([TransportResponse(status=200, body=f"ليس json {FAKE_KEY}".encode())])
        )
        with self.assertRaises(ProviderResponseError) as caught:
            provider.complete([Message("user", "مرحبًا")])
        self.assertNotIn(FAKE_KEY, str(caught.exception))

    def test_no_choices_is_response_error(self):
        provider, _ = make_provider(FakeTransport([json_response({"choices": []})]))
        with self.assertRaises(ProviderResponseError):
            provider.complete([Message("user", "مرحبًا")])

class RetryTests(unittest.TestCase):
    def test_retries_on_500_then_succeeds(self):
        transport = FakeTransport(
            [
                json_response({"error": {"message": "عطل مؤقت"}}, status=500),
                json_response(ok_payload("نجحت بعد إعادة")),
            ]
        )
        provider, delays = make_provider(transport)
        result = provider.complete([Message("user", "مرحبًا")])
        self.assertEqual(result.content, "نجحت بعد إعادة")
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(len(delays), 1)

    def test_retry_after_header_respected_and_capped(self):
        transport = FakeTransport(
            [
                json_response({"error": {"message": "بطّئ"}}, status=429, headers={"Retry-After": "999"}),
                json_response(ok_payload()),
            ]
        )
        provider, delays = make_provider(transport, retry_max_delay=3.0)
        provider.complete([Message("user", "مرحبًا")])
        self.assertEqual(delays, [3.0])

    def test_non_retryable_400_raises_immediately(self):
        transport = FakeTransport([json_response({"error": {"message": "طلب غلط"}}, status=400)])
        provider, delays = make_provider(transport)
        with self.assertRaises(ProviderHTTPError) as caught:
            provider.complete([Message("user", "مرحبًا")])
        self.assertEqual(caught.exception.status, 400)
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(delays, [])

    def test_http_error_message_redacts_key(self):
        transport = FakeTransport(
            [json_response({"error": {"message": f"المفتاح {FAKE_KEY} مرفوض"}}, status=401)]
        )
        provider, _ = make_provider(transport)
        with self.assertRaises(ProviderHTTPError) as caught:
            provider.complete([Message("user", "مرحبًا")])
        self.assertNotIn(FAKE_KEY, str(caught.exception))
        self.assertIn("[محجوب]", str(caught.exception))

    def test_timeout_retried_then_raised(self):
        transport = FakeTransport([TimeoutError(), TimeoutError(), TimeoutError()])
        provider, delays = make_provider(transport)
        with self.assertRaises(ProviderTimeoutError):
            provider.complete([Message("user", "مرحبًا")])
        self.assertEqual(len(transport.calls), 3)  # أصلية + إعادتان
        self.assertEqual(len(delays), 2)

    def test_timeout_then_success(self):
        transport = FakeTransport([TimeoutError(), json_response(ok_payload("وصل"))])
        provider, _ = make_provider(transport)
        self.assertEqual(provider.complete([Message("user", "مرحبًا")]).content, "وصل")

class SSEParsingTests(unittest.TestCase):
    def test_basic_events_comments_and_done(self):
        raw = b': ping\n\ndata: {"a": 1}\n\ndata: [DONE]\n\n'
        events = list(parse_sse_events([raw]))
        self.assertEqual([event.data for event in events], ['{"a": 1}', "[DONE]"])

    def test_multiline_data_event_id_retry(self):
        raw = "event: رسالة\nid: 42\nretry: 1500\ndata: سطر أول\ndata: سطر ثانٍ\n\n"
        (event,) = list(parse_sse_events([raw]))
        self.assertEqual(event.data, "سطر أول\nسطر ثانٍ")
        self.assertEqual(event.event, "رسالة")
        self.assertEqual(event.event_id, "42")
        self.assertEqual(event.retry, 1500)

    def test_chunks_split_mid_line_and_mid_arabic_char(self):
        raw = "data: مرحبًا بالعالم\r\n\r\ndata: [DONE]\r\n\r\n".encode("utf-8")
        pieces = [raw[index : index + 3] for index in range(0, len(raw), 3)]
        events = list(parse_sse_events(pieces))
        self.assertEqual(events[0].data, "مرحبًا بالعالم")
        self.assertEqual(events[1].data, "[DONE]")

    def test_final_event_without_trailing_blank_line(self):
        events = list(parse_sse_events([b"data: last"]))
        self.assertEqual([event.data for event in events], ["last"])

def sse_response(*payloads, status=200):
    lines = []
    for payload in payloads:
        if isinstance(payload, str):
            lines.append(f"data: {payload}\n\n")
        else:
            lines.append("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n")
    raw = "".join(lines).encode("utf-8")
    # قطع صغيرة عمدًا لاختبار تجميع البث
    chunks = [raw[index : index + 7] for index in range(0, len(raw), 7)]
    return TransportResponse(status=status, chunks=iter(chunks))

def delta_payload(text, finish=None, usage=None):
    payload = {
        "id": "chatcmpl-stream",
        "model": "test-model",
        "choices": [{"delta": {"content": text}, "finish_reason": finish}],
    }
    if usage:
        payload["usage"] = usage
    return payload

class StreamTests(unittest.TestCase):
    def test_stream_collects_deltas_usage_and_finish(self):
        transport = FakeTransport(
            [
                sse_response(
                    delta_payload("أهلًا "),
                    delta_payload("بيك"),
                    delta_payload(
                        "",
                        finish="stop",
                        usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                    ),
                    "[DONE]",
                )
            ]
        )
        provider, _ = make_provider(transport)
        chunks = list(provider.stream([Message("user", "مرحبًا")]))
        self.assertEqual("".join(chunk.delta for chunk in chunks), "أهلًا بيك")
        self.assertEqual(chunks[-1].finish_reason, "stop")
        self.assertEqual(chunks[-1].usage.total_tokens, 8)
        sent = json.loads(transport.calls[0]["body"].decode("utf-8"))
        self.assertTrue(sent["stream"])
        self.assertEqual(sent["stream_options"], {"include_usage": True})

    def test_stream_estimates_usage_when_missing(self):
        transport = FakeTransport(
            [sse_response(delta_payload("رد متدفق جميل"), delta_payload("", finish="stop"), "[DONE]")]
        )
        provider, _ = make_provider(transport)
        chunks = list(provider.stream([Message("user", "سؤال")]))
        usage_chunks = [chunk for chunk in chunks if chunk.usage]
        self.assertEqual(len(usage_chunks), 1)
        self.assertTrue(usage_chunks[0].usage.estimated)
        self.assertGreater(usage_chunks[0].usage.completion_tokens, 0)

    def test_stream_bad_json_raises_parse_error(self):
        transport = FakeTransport([sse_response("{ليس json", "[DONE]")])
        provider, _ = make_provider(transport)
        with self.assertRaises(StreamParseError):
            list(provider.stream([Message("user", "مرحبًا")]))

    def test_stream_http_error_before_body(self):
        transport = FakeTransport([json_response({"error": {"message": "ممنوع"}}, status=403)])
        provider, _ = make_provider(transport)
        with self.assertRaises(ProviderHTTPError):
            list(provider.stream([Message("user", "مرحبًا")]))

class MockProviderTests(unittest.TestCase):
    def test_arabic_greeting_reply(self):
        result = MockProvider().complete([Message("user", "مرحبًا")])
        self.assertIn("أهلًا", result.content)
        self.assertEqual(result.model, "cra-mock-ar")
        self.assertTrue(result.usage.estimated)
        self.assertGreater(result.usage.total_tokens, 0)

    def test_deterministic_same_input_same_output(self):
        provider = MockProvider()
        first = provider.complete([Message("user", "إيه أخبار الشغل النهارده؟")])
        second = provider.complete([Message("user", "إيه أخبار الشغل النهارده؟")])
        self.assertEqual(first.content, second.content)
        self.assertEqual(first.response_id, second.response_id)

    def test_question_and_statement_paths(self):
        provider = MockProvider()
        question = provider.complete([Message("user", "إزاي أتعلم برمجة؟")])
        self.assertIn("أتعلم برمجة", question.content)
        statement = provider.complete([Message("user", "عندي اجتماع بكره الصبح")])
        self.assertIn("اجتماع بكره", statement.content)

    def test_stream_reassembles_to_complete_reply(self):
        provider = MockProvider(chunk_words=2)
        messages = [Message("user", "شكرا ليك")]
        streamed = "".join(chunk.delta for chunk in provider.stream(messages))
        self.assertEqual(streamed, provider.complete(messages).content)

    def test_stream_ends_with_usage_chunk(self):
        chunks = list(MockProvider().stream([Message("user", "اختبار")]))
        self.assertEqual(chunks[-1].finish_reason, "stop")
        self.assertIsNotNone(chunks[-1].usage)
        self.assertIn("شغال", "".join(chunk.delta for chunk in chunks))

    def test_dict_messages_accepted(self):
        result = MockProvider().complete([{"role": "user", "content": "سلام عليكم"}])
        self.assertIn("وعليكم السلام", result.content)

class FactoryTests(unittest.TestCase):
    def test_no_key_falls_back_to_mock(self):
        self.assertIsInstance(create_provider(env={}), MockProvider)

    def test_mock_env_flag_forces_mock_even_with_key(self):
        provider = create_provider(env={"CRA_AI_API_KEY": FAKE_KEY, "CRA_AI_MOCK": "1"})
        self.assertIsInstance(provider, MockProvider)

    def test_key_selects_real_provider(self):
        provider = create_provider(env={"CRA_AI_API_KEY": FAKE_KEY}, transport=FakeTransport([]))
        self.assertIsInstance(provider, OpenAICompatibleProvider)
        health = provider.health()
        self.assertTrue(health["has_key"])
        self.assertNotIn(FAKE_KEY, json.dumps(health))

    def test_require_key_without_key_raises(self):
        with self.assertRaises(ProviderConfigError):
            create_provider(env={}, require_key=True)

if __name__ == "__main__":
    unittest.main(verbosity=2)
