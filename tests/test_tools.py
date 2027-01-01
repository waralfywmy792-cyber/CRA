"""Tests for cra.tools — stdlib unittest only, no network, temp workspace."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cra.tools import (  # noqa: E402
    ArgSpec, AuditLog, Sensitivity, ToolError, ToolRegistry, ToolSpec,
    ValidationError, build_default_registry, redact_secrets, validate_args,
    validate_public_url)

PUBLIC_RESOLVER = lambda host: ["93.184.216.34"]  # noqa: E731

def fake_transport(url, *, timeout, max_bytes):
    return {"status": 200, "content_type": "text/html",
            "body": b"<html>hello world</html>"}

class RegistryFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name) / "ws"
        self.registry = build_default_registry(
            self.workspace,
            transport=fake_transport,
            resolver=PUBLIC_RESOLVER,
            clock=lambda: datetime(2027, 1, 1, 12, 0, 0,
                                   tzinfo=timezone.utc),
        )

    def call_ok(self, name, args=None, **flags):
        result = self.registry.call(name, args or {}, **flags)
        self.assertTrue(result.ok, f"{name} failed: {result.error}")
        return result

    def call_json(self, name, args=None, **flags):
        return json.loads(self.call_ok(name, args, **flags).output)

class TestRegistryPolicy(RegistryFixture):
    def test_all_builtin_tools_registered(self):
        self.assertEqual(
            self.registry.names(),
            ["calculator", "current_time", "date_offset", "fetch_url",
             "list_files", "read_file", "search_texts", "summarize_text",
             "unit_convert", "write_file"])

    def test_unknown_tool_is_error_not_exception(self):
        result = self.registry.call("shell", {"cmd": "ls"})
        self.assertFalse(result.ok)
        self.assertIn("unknown tool", result.error)

    def test_no_shell_like_tool_exists(self):
        for name in ("shell", "exec", "run_command", "eval", "python"):
            self.assertIsNone(self.registry.get(name))

    def test_duplicate_registration_rejected(self):
        spec = ToolSpec("dup_tool", "x", Sensitivity.READ,
                        lambda args: "ok")
        registry = ToolRegistry()
        registry.register(spec)
        with self.assertRaises(ValueError):
            registry.register(spec)

    def test_invalid_tool_name_rejected(self):
        with self.assertRaises(ValueError):
            ToolSpec("Bad Name!", "x", Sensitivity.READ, lambda a: "ok")

    def test_write_requires_allow_flag(self):
        result = self.registry.call(
            "write_file", {"path": "a.txt", "content": "hi"})
        self.assertFalse(result.ok)
        self.assertIn("allow_write", result.error)
        self.assertFalse((self.workspace / "a.txt").exists())

    def test_external_requires_allow_flag(self):
        result = self.registry.call(
            "fetch_url", {"url": "https://example.com/"})
        self.assertFalse(result.ok)
        self.assertIn("allow_external", result.error)

    def test_describe_all_filters_by_sensitivity(self):
        read_only = self.registry.describe_all(Sensitivity.READ)
        names = {d["name"] for d in read_only}
        self.assertNotIn("write_file", names)
        self.assertNotIn("fetch_url", names)
        self.assertIn("calculator", names)
        calc = next(d for d in read_only if d["name"] == "calculator")
        self.assertEqual(calc["sensitivity"], "read")
        self.assertEqual(calc["parameters"]["required"], ["expression"])
        self.assertFalse(calc["parameters"]["additionalProperties"])

    def test_handler_exception_becomes_error_result(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            "boom_tool", "x", Sensitivity.READ,
            lambda args: 1 / 0))
        result = registry.call("boom_tool")
        self.assertFalse(result.ok)
        self.assertIn("ZeroDivisionError", result.error)

    def test_timeout(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            "slow_tool", "x", Sensitivity.READ,
            lambda args: time.sleep(2) or "done", timeout_s=0.05))
        started = time.perf_counter()
        result = registry.call("slow_tool")
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertFalse(result.ok)
        self.assertIn("timed out", result.error)

    def test_output_truncated_to_cap(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            "loud_tool", "x", Sensitivity.READ,
            lambda args: "x" * 5000, max_output_chars=500))
        result = registry.call("loud_tool")
        self.assertTrue(result.ok)
        self.assertTrue(result.truncated)
        self.assertLessEqual(len(result.output), 500)
        self.assertIn("truncated", result.output)

    def test_secrets_redacted_from_output(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            "leaky_tool", "x", Sensitivity.READ,
            lambda args: "key is sk-1234567890abcdefghij ok"))
        result = registry.call("leaky_tool")
        self.assertNotIn("sk-1234567890abcdefghij", result.output)
        self.assertGreaterEqual(result.redactions, 1)

class TestValidation(unittest.TestCase):
    SPECS = (
        ArgSpec("name", "string", min_length=1, max_length=5),
        ArgSpec("count", "integer", required=False, default=3,
                minimum=0, maximum=10),
        ArgSpec("ratio", "number", required=False),
        ArgSpec("flag", "boolean", required=False, default=False),
        ArgSpec("mode", "string", required=False, enum=("a", "b")),
        ArgSpec("tags", "array", required=False, items_type="string",
                max_length=3),
    )

    def test_defaults_filled(self):
        cleaned = validate_args(self.SPECS, {"name": "x"})
        self.assertEqual(cleaned["count"], 3)
        self.assertEqual(cleaned["flag"], False)

    def test_unknown_argument_rejected(self):
        with self.assertRaises(ValidationError):
            validate_args(self.SPECS, {"name": "x", "evil": 1})

    def test_missing_required_rejected(self):
        with self.assertRaises(ValidationError):
            validate_args(self.SPECS, {})

    def test_bool_is_not_integer(self):
        with self.assertRaises(ValidationError):
            validate_args(self.SPECS, {"name": "x", "count": True})

    def test_integer_rejects_float_and_string(self):
        for bad in (1.5, "3"):
            with self.assertRaises(ValidationError):
                validate_args(self.SPECS, {"name": "x", "count": bad})

    def test_bounds_enforced(self):
        for bad in (-1, 11):
            with self.assertRaises(ValidationError):
                validate_args(self.SPECS, {"name": "x", "count": bad})

    def test_string_length_enforced(self):
        with self.assertRaises(ValidationError):
            validate_args(self.SPECS, {"name": "toolongname"})

    def test_non_finite_number_rejected(self):
        with self.assertRaises(ValidationError):
            validate_args(self.SPECS, {"name": "x", "ratio": math.inf})

    def test_enum_enforced(self):
        with self.assertRaises(ValidationError):
            validate_args(self.SPECS, {"name": "x", "mode": "c"})

    def test_array_items_and_length(self):
        cleaned = validate_args(self.SPECS, {"name": "x", "tags": ["a"]})
        self.assertEqual(cleaned["tags"], ["a"])
        with self.assertRaises(ValidationError):
            validate_args(self.SPECS, {"name": "x", "tags": [1]})
        with self.assertRaises(ValidationError):
            validate_args(self.SPECS,
                          {"name": "x", "tags": ["a", "b", "c", "d"]})

    def test_args_must_be_object(self):
        with self.assertRaises(ValidationError):
            validate_args(self.SPECS, ["name"])  # type: ignore[arg-type]

    def test_pattern_enforced_via_registry(self):
        registry = build_default_registry(tempfile.mkdtemp())
        result = registry.call("date_offset",
                               {"date": "01/01/2027", "days": 1})
        self.assertFalse(result.ok)
        self.assertIn("invalid arguments", result.error)

class TestRedaction(unittest.TestCase):
    def test_various_secret_shapes(self):
        samples = [
            "api_key=abc123secret",
            "password: hunter2",
            "Authorization: Bearer abcdefghijklmnop",
            "token ghp_1234567890abcdefghij1234 end",
            "aws AKIAIOSFODNN7EXAMPLE here",
            "https://user:s3cr3tpass@example.com/path",
            "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signaturepart",
        ]
        for sample in samples:
            scrubbed, count = redact_secrets(sample)
            self.assertGreaterEqual(count, 1, sample)
            self.assertIn("[REDACTED]", scrubbed, sample)

    def test_private_key_block_removed(self):
        text = ("before\n-----BEGIN PRIVATE KEY-----\nMIIabc\n"
                "-----END PRIVATE KEY-----\nafter")
        scrubbed, count = redact_secrets(text)
        self.assertEqual(count, 1)
        self.assertNotIn("MIIabc", scrubbed)
        self.assertIn("before", scrubbed)

    def test_plain_text_untouched(self):
        scrubbed, count = redact_secrets("the cat sat on the mat")
        self.assertEqual(count, 0)
        self.assertEqual(scrubbed, "the cat sat on the mat")

class TestCalculator(RegistryFixture):
    def calc(self, expression):
        return self.call_json("calculator", {"expression": expression})

    def test_basic_arithmetic(self):
        self.assertEqual(self.calc("2 + 3 * 4")["result"], 14)
        self.assertEqual(self.calc("(2 + 3) * 4")["result"], 20)
        self.assertEqual(self.calc("7 // 2")["result"], 3)
        self.assertEqual(self.calc("7 % 3")["result"], 1)
        self.assertEqual(self.calc("2 ** 10")["result"], 1024)
        self.assertEqual(self.calc("-5 + +3")["result"], -2)
        self.assertAlmostEqual(self.calc("1 / 3")["result"], 1 / 3)

    def test_functions_and_constants(self):
        self.assertEqual(self.calc("sqrt(16)")["result"], 4)
        self.assertEqual(self.calc("max(1, 9, 3)")["result"], 9)
        self.assertEqual(self.calc("factorial(5)")["result"], 120)
        self.assertEqual(self.calc("gcd(12, 18)")["result"], 6)
        self.assertAlmostEqual(self.calc("pi")["result"], math.pi)
        self.assertAlmostEqual(self.calc("log(e)")["result"], 1.0)

    def test_rejects_code_execution_attempts(self):
        for evil in ("__import__('os')", "open('/etc/passwd')",
                     "().__class__", "[1, 2][0]", "x + 1",
                     "lambda: 1", "1 if True else 2", "'a' * 3"):
            result = self.registry.call("calculator",
                                        {"expression": evil})
            self.assertFalse(result.ok, evil)

    def test_division_by_zero(self):
        result = self.registry.call("calculator", {"expression": "1/0"})
        self.assertFalse(result.ok)
        self.assertIn("division by zero", result.error)

    def test_power_blowup_rejected_fast(self):
        started = time.perf_counter()
        result = self.registry.call("calculator",
                                    {"expression": "9 ** 9 ** 9"})
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertFalse(result.ok)

    def test_syntax_error_reported(self):
        result = self.registry.call("calculator", {"expression": "2 +"})
        self.assertFalse(result.ok)

class TestTimeAndUnits(RegistryFixture):
    def test_current_time_fixed_clock(self):
        out = self.call_json("current_time", {"timezone": "UTC"})
        self.assertEqual(out["date"], "2027-01-01")
        self.assertEqual(out["time"], "12:00:00")
        self.assertEqual(out["weekday"], "Friday")

    def test_current_time_timezone_shift(self):
        out = self.call_json("current_time",
                             {"timezone": "Africa/Cairo"})
        self.assertEqual(out["time"], "14:00:00")  # UTC+2 in January

    def test_current_time_bad_timezone(self):
        result = self.registry.call("current_time",
                                    {"timezone": "Nowhere/Special"})
        self.assertFalse(result.ok)

    def test_date_offset(self):
        out = self.call_json("date_offset",
                             {"date": "2027-01-01", "days": 31})
        self.assertEqual(out["result"], "2027-02-01")
        out = self.call_json("date_offset",
                             {"date": "2027-03-01", "days": -1})
        self.assertEqual(out["result"], "2027-02-28")

    def test_unit_conversions(self):
        cases = [
            (1, "km", "m", 1000.0),
            (100, "cm", "m", 1.0),
            (1, "mi", "km", 1.609344),
            (1, "kg", "g", 1000.0),
            (2, "h", "min", 120.0),
            (1, "GiB", "MiB", 1024.0),
            (36, "km/h", "m/s", 10.0),
            (0, "c", "f", 32.0),
            (100, "c", "k", 373.15),
            (32, "f", "c", 0.0),
        ]
        for value, src, dst, expected in cases:
            out = self.call_json("unit_convert", {
                "value": value, "from_unit": src, "to_unit": dst})
            self.assertAlmostEqual(out["result"], expected, places=6,
                                   msg=f"{value} {src}->{dst}")

    def test_unit_mismatch_rejected(self):
        result = self.registry.call("unit_convert", {
            "value": 1, "from_unit": "km", "to_unit": "kg"})
        self.assertFalse(result.ok)
        result = self.registry.call("unit_convert", {
            "value": 1, "from_unit": "c", "to_unit": "m"})
        self.assertFalse(result.ok)

    def test_below_absolute_zero_rejected(self):
        result = self.registry.call("unit_convert", {
            "value": -300, "from_unit": "c", "to_unit": "k"})
        self.assertFalse(result.ok)

class TestTextTools(RegistryFixture):
    TEXT = (
        "Cats are small domestic animals. Cats sleep for long hours. "
        "Dogs are loyal animals that enjoy walks. "
        "Cats groom themselves carefully every day. "
        "Birds can fly over long distances."
    )

    def test_summarize_picks_relevant_sentences(self):
        out = self.call_json("summarize_text",
                             {"text": self.TEXT, "max_sentences": 2})
        self.assertEqual(out["sentences_used"], 2)
        self.assertIn("Cats", out["summary"])
        self.assertEqual(out["stats"]["sentences"], 5)
        self.assertGreater(out["stats"]["words"], 20)
        self.assertIn("cats", out["stats"]["top_words"])

    def test_summarize_short_text_returns_all(self):
        out = self.call_json("summarize_text",
                             {"text": "One sentence only.",
                              "max_sentences": 3})
        self.assertEqual(out["summary"], "One sentence only.")

    def test_search_texts_ranking_and_snippets(self):
        out = self.call_json("search_texts", {
            "query": "cat",
            "documents": ["dogs only here", "cat cat cat", "one cat"],
        })
        self.assertEqual(out["documents_searched"], 3)
        self.assertEqual(out["documents_matched"], 2)
        self.assertEqual(out["results"][0]["document"], 1)
        self.assertEqual(out["results"][0]["matches"], 3)
        self.assertIn("cat", out["results"][0]["snippets"][0])

    def test_search_case_sensitive(self):
        out = self.call_json("search_texts", {
            "query": "Cat", "documents": ["cat Cat CAT"],
            "case_sensitive": True})
        self.assertEqual(out["results"][0]["matches"], 1)

    def test_search_no_match(self):
        out = self.call_json("search_texts", {
            "query": "zebra", "documents": ["nothing here"]})
        self.assertEqual(out["documents_matched"], 0)
        self.assertEqual(out["results"], [])

class TestWorkspaceFiles(RegistryFixture):
    def write(self, path, content, **extra):
        return self.registry.call(
            "write_file", {"path": path, "content": content, **extra},
            allow_write=True)

    def test_write_then_read_roundtrip(self):
        result = self.write("notes/hello.txt", "مرحبا بالعالم")
        self.assertTrue(result.ok, result.error)
        out = self.call_json("read_file", {"path": "notes/hello.txt"})
        self.assertEqual(out["content"], "مرحبا بالعالم")
        self.assertFalse(out["truncated"])

    def test_overwrite_refused_by_default(self):
        self.assertTrue(self.write("a.txt", "one").ok)
        result = self.write("a.txt", "two")
        self.assertFalse(result.ok)
        result = self.write("a.txt", "two", overwrite=True)
        self.assertTrue(result.ok)
        out = self.call_json("read_file", {"path": "a.txt"})
        self.assertEqual(out["content"], "two")

    def test_traversal_rejected(self):
        for evil in ("../escape.txt", "sub/../../escape.txt",
                     "/etc/passwd", "..", "../.."):
            result = self.write(evil, "x")
            self.assertFalse(result.ok, evil)
            result = self.registry.call("read_file", {"path": evil})
            self.assertFalse(result.ok, evil)

    def test_symlink_escape_rejected(self):
        outside = Path(self._tmp.name) / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret", encoding="utf-8")
        try:
            os.symlink(outside, self.workspace / "link")
        except OSError:
            self.skipTest("symlinks unavailable")
        result = self.registry.call("read_file",
                                    {"path": "link/secret.txt"})
        self.assertFalse(result.ok)
        result = self.write("link/new.txt", "x")
        self.assertFalse(result.ok)
        self.assertFalse((outside / "new.txt").exists())

    def test_read_missing_and_binary(self):
        result = self.registry.call("read_file", {"path": "nope.txt"})
        self.assertFalse(result.ok)
        (self.workspace / "bin.dat").write_bytes(b"\x00\x01\x02")
        result = self.registry.call("read_file", {"path": "bin.dat"})
        self.assertFalse(result.ok)
        self.assertIn("binary", result.error)

    def test_read_truncation_flag(self):
        self.write("big.txt", "x" * 500)
        out = self.call_json("read_file",
                             {"path": "big.txt", "max_chars": 100})
        self.assertTrue(out["truncated"])
        self.assertEqual(len(out["content"]), 100)

    def test_list_files(self):
        self.write("a.txt", "a")
        self.write("sub/b.txt", "bb")
        self.write("sub/c.md", "ccc")
        out = self.call_json("list_files", {})
        paths = {entry["path"] for entry in out["entries"]}
        self.assertIn("a.txt", paths)
        self.assertIn("sub", paths)
        out = self.call_json("list_files", {
            "subdir": "sub", "pattern": "*.txt"})
        self.assertEqual([e["path"] for e in out["entries"]],
                         ["sub/b.txt"])
        out = self.call_json("list_files", {"recursive": True})
        self.assertGreaterEqual(out["count"], 4)

    def test_list_pattern_traversal_rejected(self):
        result = self.registry.call("list_files",
                                    {"pattern": "../*.txt"})
        self.assertFalse(result.ok)

class TestFetchUrl(RegistryFixture):
    def fetch(self, url, **extra):
        return self.registry.call("fetch_url", {"url": url, **extra},
                                  allow_external=True)

    def test_fetch_ok_via_injected_transport(self):
        result = self.fetch("https://example.com/page")
        self.assertTrue(result.ok, result.error)
        out = json.loads(result.output)
        self.assertEqual(out["status"], 200)
        self.assertIn("hello world", out["content"])

    def test_private_and_loopback_ips_rejected(self):
        for url in ("http://127.0.0.1/admin", "http://10.0.0.5/",
                    "http://192.168.1.1/", "http://172.16.0.1/",
                    "http://169.254.169.254/latest/meta-data/",
                    "http://[::1]/", "http://0.0.0.0/"):
            result = self.fetch(url)
            self.assertFalse(result.ok, url)

    def test_internal_hostnames_rejected(self):
        for url in ("http://localhost:8000/", "http://db.internal/",
                    "http://printer.local/", "http://server.lan/"):
            result = self.fetch(url)
            self.assertFalse(result.ok, url)

    def test_hostname_resolving_to_private_rejected(self):
        registry = build_default_registry(
            self.workspace, transport=fake_transport,
            resolver=lambda host: ["10.1.2.3"])
        result = registry.call("fetch_url",
                               {"url": "https://sneaky.example.com/"},
                               allow_external=True)
        self.assertFalse(result.ok)
        self.assertIn("non-public", result.error)

    def test_mixed_dns_answers_rejected(self):
        # One public + one private answer is still a refusal.
        with self.assertRaises(ToolError):
            validate_public_url(
                "https://example.com/",
                resolver=lambda host: ["93.184.216.34", "127.0.0.1"])

    def test_bad_schemes_ports_and_credentials_rejected(self):
        for url in ("file:///etc/passwd", "ftp://example.com/",
                    "gopher://example.com/", "https://example.com:8443/",
                    "https://user:pass@example.com/"):
            result = self.fetch(url)
            self.assertFalse(result.ok, url)

    def test_public_literal_ip_allowed(self):
        result = self.fetch("https://93.184.216.34/")
        self.assertTrue(result.ok, result.error)

    def test_binary_content_type_rejected(self):
        registry = build_default_registry(
            self.workspace,
            transport=lambda url, *, timeout, max_bytes: {
                "status": 200, "content_type": "application/octet-stream",
                "body": b"\x00\x01"},
            resolver=PUBLIC_RESOLVER)
        result = registry.call("fetch_url",
                               {"url": "https://example.com/x.bin"},
                               allow_external=True)
        self.assertFalse(result.ok)

    def test_content_truncated_to_max_chars(self):
        registry = build_default_registry(
            self.workspace,
            transport=lambda url, *, timeout, max_bytes: {
                "status": 200, "content_type": "text/plain",
                "body": "y" * 5000},
            resolver=PUBLIC_RESOLVER)
        result = registry.call(
            "fetch_url",
            {"url": "https://example.com/", "max_chars": 100},
            allow_external=True)
        out = json.loads(result.output)
        self.assertTrue(out["truncated"])
        self.assertEqual(len(out["content"]), 100)

class TestAuditLog(RegistryFixture):
    def test_every_call_audited_including_denied(self):
        self.registry.call("calculator", {"expression": "1+1"})
        self.registry.call("write_file",
                           {"path": "a.txt", "content": "x"})  # denied
        self.registry.call("nope_tool", {})                    # unknown
        self.registry.call("calculator", {"expression": 5})    # invalid
        entries = self.registry.audit.entries()
        self.assertEqual(len(entries), 4)
        self.assertEqual([e.ok for e in entries],
                         [True, False, False, False])
        self.assertEqual(entries[1].sensitivity, "write")
        self.assertEqual(entries[2].sensitivity, "unknown")
        for entry in entries:
            self.assertGreaterEqual(entry.duration_ms, 0)
            self.assertTrue(entry.timestamp)

    def test_audit_args_are_redacted(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            "echo_tool", "x", Sensitivity.READ,
            lambda args: args["text"],
            args=(ArgSpec("text", "string"),)))
        registry.call("echo_tool",
                      {"text": "api_key=supersecretvalue"})
        entry = registry.audit.entries()[0]
        self.assertNotIn("supersecretvalue", entry.args_summary)

    def test_audit_sink_and_jsonl(self):
        seen = []
        audit = AuditLog(sink=seen.append)
        registry = build_default_registry(self.workspace, audit=audit)
        registry.call("calculator", {"expression": "2+2"})
        self.assertEqual(len(seen), 1)
        lines = audit.to_jsonl().splitlines()
        self.assertEqual(len(lines), 1)
        parsed = json.loads(lines[0])
        self.assertEqual(parsed["tool"], "calculator")
        self.assertTrue(parsed["ok"])

if __name__ == "__main__":
    unittest.main()
