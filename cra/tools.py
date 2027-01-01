"""Safe tool system for an original AI assistant (Python 3.11 stdlib only).

Design rules
------------
* Only explicitly registered tools can run.  There is no shell, no ``eval``
  of arbitrary code, and no dynamic import path anywhere in this module.
* Every tool declares an argument schema; arguments are validated for type,
  bounds, length, pattern and enum membership *before* the handler runs.
* Every tool is classified ``read`` / ``write`` / ``external``.  Write and
  external tools refuse to run unless the caller passes the matching
  ``allow_write`` / ``allow_external`` flag, so a model cannot silently
  escalate from reading to mutating or reaching the network.
* Each call runs under a per-tool timeout, its output is size-capped and
  scrubbed of anything that looks like a secret, and an audit entry is
  recorded (including for denied, invalid and unknown-tool calls).

File tools are confined to one workspace directory (symlink escapes are
rejected after path resolution).  The URL tool only speaks http/https to
public addresses: literal private/loopback/link-local/reserved IPs are
rejected, hostnames are resolved and every resulting address must be
global, and redirects are re-validated.  Residual risk: with the default
transport the hostname is resolved again by ``urllib`` when connecting,
so a hostile DNS server could still attempt rebinding between the check
and the connect; pinning the validated IP would be needed to close that
fully, which stdlib ``urllib`` does not support cleanly.  Tests inject a
fake transport and resolver, so no real network is touched.
"""

from __future__ import annotations

import ast
import copy
import ipaddress
import json
import math
import os
import re
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

__all__ = ["ArgSpec", "AuditEntry", "AuditLog", "Sensitivity", "ToolError",
           "ToolRegistry", "ToolResult", "ToolSpec", "ValidationError",
           "build_default_registry", "redact_secrets", "validate_args",
           "validate_public_url"]

# ---------------------------------------------------------------------------
# Errors and sensitivity classification
# ---------------------------------------------------------------------------

class ToolError(Exception):
    """A tool failed in an expected, reportable way."""

class ValidationError(ToolError):
    """Arguments did not match the tool's declared schema."""

class Sensitivity(Enum):
    """How much trust a tool needs before it may run."""

    READ = "read"          # pure computation or reading confined data
    WRITE = "write"        # mutates local state (files)
    EXTERNAL = "external"  # reaches outside the process (network)

# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # PEM private key blocks (whole block).
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
                re.DOTALL), "[REDACTED PRIVATE KEY]"),
    # Authorization headers / bearer tokens.
    (re.compile(r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic|token)\s+)\S+"),
     r"\1[REDACTED]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+/=]{8,}"), "Bearer [REDACTED]"),
    # key=value / key: value style secrets.
    (re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|secret|"
                r"password|passwd|pwd|client[_-]?secret|private[_-]?key)"
                r"(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|\S+)"),
     r"\1\2[REDACTED]"),
    # Well-known token shapes.
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED]"),
    # JWTs (three base64url segments, header starts with eyJ).
    (re.compile(r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b"),
     "[REDACTED]"),
    # Credentials embedded in URLs: scheme://user:pass@host
    (re.compile(r"(://[^/\s:@]+:)[^/\s@]+(@)"), r"\1[REDACTED]\2"),
)

def redact_secrets(text: str) -> tuple[str, int]:
    """Return ``(scrubbed_text, number_of_redactions)``."""
    total = 0
    for pattern, replacement in _SECRET_PATTERNS:
        text, count = pattern.subn(replacement, text)
        total += count
    return text, total

# ---------------------------------------------------------------------------
# Argument schema and validation
# ---------------------------------------------------------------------------

_ARG_TYPES = ("string", "integer", "number", "boolean", "array", "object")

@dataclass(frozen=True)
class ArgSpec:
    """Schema for one tool argument.

    ``minimum``/``maximum`` bound numeric values; ``min_length`` /
    ``max_length`` bound string length or array item count; ``pattern``
    must match the whole string; ``enum`` restricts to listed values;
    ``items_type`` checks every element of an array.
    """

    name: str
    type: str
    required: bool = True
    default: Any = None
    description: str = ""
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    pattern: Optional[str] = None
    enum: Optional[tuple[Any, ...]] = None
    items_type: Optional[str] = None

    def __post_init__(self) -> None:
        if self.type not in _ARG_TYPES:
            raise ValueError(f"arg {self.name!r}: unknown type {self.type!r}")
        if self.items_type is not None and self.items_type not in _ARG_TYPES:
            raise ValueError(f"arg {self.name!r}: unknown items_type")
        if self.pattern is not None:
            re.compile(self.pattern)  # fail fast on a broken pattern

def _check_scalar(spec: ArgSpec, value: Any, label: str) -> Any:
    """Type-check one scalar value; returns it unchanged or raises."""
    kind = spec.type if label == spec.name else spec.items_type
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ValidationError(f"{label}: expected boolean")
    elif kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValidationError(f"{label}: expected integer")
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"{label}: expected number")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValidationError(f"{label}: number must be finite")
    elif kind == "string":
        if not isinstance(value, str):
            raise ValidationError(f"{label}: expected string")
    elif kind == "array":
        if not isinstance(value, list):
            raise ValidationError(f"{label}: expected array")
    elif kind == "object":
        if not isinstance(value, dict):
            raise ValidationError(f"{label}: expected object")
    return value

def _validate_value(spec: ArgSpec, value: Any) -> Any:
    _check_scalar(spec, value, spec.name)
    if spec.type in ("integer", "number"):
        if spec.minimum is not None and value < spec.minimum:
            raise ValidationError(f"{spec.name}: must be >= {spec.minimum}")
        if spec.maximum is not None and value > spec.maximum:
            raise ValidationError(f"{spec.name}: must be <= {spec.maximum}")
    if spec.type in ("string", "array"):
        if spec.min_length is not None and len(value) < spec.min_length:
            raise ValidationError(
                f"{spec.name}: length must be >= {spec.min_length}")
        if spec.max_length is not None and len(value) > spec.max_length:
            raise ValidationError(
                f"{spec.name}: length must be <= {spec.max_length}")
    if spec.type == "string" and spec.pattern is not None:
        if re.fullmatch(spec.pattern, value) is None:
            raise ValidationError(f"{spec.name}: does not match required pattern")
    if spec.type == "array" and spec.items_type is not None:
        for index, item in enumerate(value):
            _check_scalar(spec, item, f"{spec.name}[{index}]")
    if spec.enum is not None and value not in spec.enum:
        allowed = ", ".join(repr(v) for v in spec.enum[:20])
        raise ValidationError(f"{spec.name}: must be one of: {allowed}")
    return value

def validate_args(specs: Sequence[ArgSpec], args: Any) -> dict[str, Any]:
    """Validate ``args`` against ``specs``; return a cleaned dict.

    Unknown arguments are rejected (a model hallucinating a parameter
    must not be silently ignored), missing required ones are rejected,
    and defaults are deep-copied in for omitted optional ones.
    """
    if not isinstance(args, dict):
        raise ValidationError("arguments must be an object")
    known = {spec.name for spec in specs}
    unknown = sorted(set(args) - known)
    if unknown:
        raise ValidationError(f"unknown argument(s): {', '.join(unknown)}")
    cleaned: dict[str, Any] = {}
    for spec in specs:
        if spec.name not in args:
            if spec.required:
                raise ValidationError(f"missing required argument: {spec.name}")
            if spec.default is not None:
                cleaned[spec.name] = copy.deepcopy(spec.default)
            continue
        cleaned[spec.name] = _validate_value(spec, args[spec.name])
    return cleaned

# ---------------------------------------------------------------------------
# Tool specification, result, audit log
# ---------------------------------------------------------------------------

_TOOL_NAME_RE = re.compile(r"[a-z][a-z0-9_]{1,63}")

@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    sensitivity: Sensitivity
    handler: Callable[[dict[str, Any]], Any]
    args: tuple[ArgSpec, ...] = ()
    timeout_s: float = 5.0
    max_output_chars: int = 20_000

    def __post_init__(self) -> None:
        if _TOOL_NAME_RE.fullmatch(self.name) is None:
            raise ValueError(f"invalid tool name: {self.name!r}")
        if not 0.01 <= self.timeout_s <= 60.0:
            raise ValueError("timeout_s must be within [0.01, 60]")
        if not 100 <= self.max_output_chars <= 200_000:
            raise ValueError("max_output_chars must be within [100, 200000]")
        names = [arg.name for arg in self.args]
        if len(names) != len(set(names)):
            raise ValueError(f"tool {self.name}: duplicate argument names")

    def describe(self) -> dict[str, Any]:
        """JSON-schema-like description suitable for showing to a model."""
        properties: dict[str, Any] = {}
        for arg in self.args:
            prop: dict[str, Any] = {"type": arg.type}
            if arg.description:
                prop["description"] = arg.description
            if arg.minimum is not None:
                prop["minimum"] = arg.minimum
            if arg.maximum is not None:
                prop["maximum"] = arg.maximum
            if arg.min_length is not None:
                prop["minLength"] = arg.min_length
            if arg.max_length is not None:
                prop["maxLength"] = arg.max_length
            if arg.pattern is not None:
                prop["pattern"] = arg.pattern
            if arg.enum is not None:
                prop["enum"] = list(arg.enum)
            if arg.items_type is not None:
                prop["items"] = {"type": arg.items_type}
            if not arg.required and arg.default is not None:
                prop["default"] = arg.default
            properties[arg.name] = prop
        return {
            "name": self.name,
            "description": self.description,
            "sensitivity": self.sensitivity.value,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": [a.name for a in self.args if a.required],
                "additionalProperties": False,
            },
        }

@dataclass(frozen=True)
class ToolResult:
    """Outcome of one call. ``output`` is always text (JSON for dicts)."""

    ok: bool
    tool: str
    output: str = ""
    error: str = ""
    duration_ms: float = 0.0
    truncated: bool = False
    redactions: int = 0

@dataclass(frozen=True)
class AuditEntry:
    timestamp: str          # ISO-8601 UTC
    tool: str
    sensitivity: str        # read/write/external, or "unknown"
    ok: bool
    duration_ms: float
    args_summary: str       # redacted, truncated JSON
    error: str = ""

class AuditLog:
    """Thread-safe in-memory audit trail with an optional sink callback."""

    def __init__(self, sink: Optional[Callable[[AuditEntry], None]] = None,
                 max_entries: int = 10_000) -> None:
        self._entries: list[AuditEntry] = []
        self._lock = threading.Lock()
        self._sink = sink
        self._max_entries = max_entries

    def record(self, entry: AuditEntry) -> None:
        with self._lock:
            self._entries.append(entry)
            if len(self._entries) > self._max_entries:
                del self._entries[: len(self._entries) - self._max_entries]
        if self._sink is not None:
            try:
                self._sink(entry)
            except Exception:
                pass  # auditing must never break the tool call itself

    def entries(self) -> list[AuditEntry]:
        with self._lock:
            return list(self._entries)

    def to_jsonl(self) -> str:
        lines = []
        for entry in self.entries():
            lines.append(json.dumps({
                "timestamp": entry.timestamp,
                "tool": entry.tool,
                "sensitivity": entry.sensitivity,
                "ok": entry.ok,
                "duration_ms": round(entry.duration_ms, 3),
                "args": entry.args_summary,
                "error": entry.error,
            }, ensure_ascii=False))
        return "\n".join(lines)

def _args_summary(args: Any) -> str:
    try:
        text = json.dumps(args, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = repr(args)
    text, _ = redact_secrets(text)
    return text[:200] + ("…" if len(text) > 200 else "")

# ---------------------------------------------------------------------------
# Registry: the only way to run a tool
# ---------------------------------------------------------------------------

class ToolRegistry:
    """Holds registered tools and executes calls under policy."""

    def __init__(self, audit: Optional[AuditLog] = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.audit = audit if audit is not None else AuditLog()

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"tool already registered: {spec.name}")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe_all(self, max_sensitivity: Optional[Sensitivity] = None
                     ) -> list[dict[str, Any]]:
        order = {Sensitivity.READ: 0, Sensitivity.WRITE: 1,
                 Sensitivity.EXTERNAL: 2}
        specs = [self._tools[name] for name in self.names()]
        if max_sensitivity is not None:
            specs = [s for s in specs
                     if order[s.sensitivity] <= order[max_sensitivity]]
        return [spec.describe() for spec in specs]

    def call(self, name: str, args: Optional[dict[str, Any]] = None, *,
             allow_write: bool = False,
             allow_external: bool = False) -> ToolResult:
        """Run one registered tool.  Never raises for tool-level failures."""
        started = time.perf_counter()
        raw_args: Any = {} if args is None else args
        spec = self._tools.get(name)

        def finish(ok: bool, output: str = "", error: str = "",
                   truncated: bool = False, redactions: int = 0) -> ToolResult:
            duration_ms = (time.perf_counter() - started) * 1000.0
            clean_error, error_redactions = redact_secrets(error)
            self.audit.record(AuditEntry(
                timestamp=datetime.now(timezone.utc).isoformat(),
                tool=name,
                sensitivity=spec.sensitivity.value if spec else "unknown",
                ok=ok,
                duration_ms=duration_ms,
                args_summary=_args_summary(raw_args),
                error=clean_error[:500],
            ))
            return ToolResult(
                ok=ok, tool=name, output=output, error=clean_error,
                duration_ms=duration_ms, truncated=truncated,
                redactions=redactions + error_redactions)

        if spec is None:
            return finish(False, error=f"unknown tool: {name!r} "
                                       f"(registered: {', '.join(self.names())})")
        if spec.sensitivity is Sensitivity.WRITE and not allow_write:
            return finish(False, error=f"tool {name!r} is a write tool and "
                                       "requires allow_write=True")
        if spec.sensitivity is Sensitivity.EXTERNAL and not allow_external:
            return finish(False, error=f"tool {name!r} is an external tool "
                                       "and requires allow_external=True")
        try:
            cleaned = validate_args(spec.args, raw_args)
        except ValidationError as exc:
            return finish(False, error=f"invalid arguments: {exc}")

        executor = ThreadPoolExecutor(max_workers=1,
                                      thread_name_prefix=f"tool-{name}")
        try:
            future = executor.submit(spec.handler, cleaned)
            try:
                raw_output = future.result(timeout=spec.timeout_s)
            except FutureTimeoutError:
                # The worker thread cannot be killed; it is abandoned and
                # its result discarded.  Handlers must therefore be safe
                # to leave running (ours are bounded and side-effect-light).
                return finish(False, error=f"tool {name!r} timed out after "
                                           f"{spec.timeout_s:g}s")
        except ToolError as exc:
            return finish(False, error=str(exc))
        except Exception as exc:  # handler bug: report, never propagate
            return finish(False, error=f"tool {name!r} failed: "
                                       f"{type(exc).__name__}: {exc}")
        finally:
            executor.shutdown(wait=False)

        if isinstance(raw_output, str):
            text = raw_output
        else:
            text = json.dumps(raw_output, ensure_ascii=False, default=str)
        text, redactions = redact_secrets(text)
        truncated = len(text) > spec.max_output_chars
        if truncated:
            marker = f"\n…[output truncated at {spec.max_output_chars} chars]"
            text = text[: spec.max_output_chars - len(marker)] + marker
        return finish(True, output=text, truncated=truncated,
                      redactions=redactions)

# ---------------------------------------------------------------------------
# Calculator: arithmetic over a whitelisted AST, never eval()
# ---------------------------------------------------------------------------

_CALC_FUNCTIONS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt, "abs": abs, "min": min, "max": max,
    "round": round, "floor": math.floor, "ceil": math.ceil,
    "log": math.log, "log10": math.log10, "log2": math.log2,
    "exp": math.exp, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "factorial": math.factorial, "gcd": math.gcd,
}
_CALC_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_CALC_BINOPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
}
_MAX_CALC_NODES = 200
_MAX_CALC_DEPTH = 50

def _calc_eval(node: ast.AST, depth: int = 0) -> float:
    if depth > _MAX_CALC_DEPTH:
        raise ToolError("expression nested too deeply")
    if isinstance(node, ast.Expression):
        return _calc_eval(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError("only numeric literals are allowed")
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in _CALC_CONSTANTS:
            return _CALC_CONSTANTS[node.id]
        raise ToolError(f"unknown name: {node.id!r} "
                        f"(constants: {', '.join(sorted(_CALC_CONSTANTS))})")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _calc_eval(node.operand, depth + 1)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _calc_eval(node.left, depth + 1)
        right = _calc_eval(node.right, depth + 1)
        if isinstance(node.op, ast.Pow):
            # Guard against 9**9**9-style blow-ups before computing.
            if abs(right) > 1000:
                raise ToolError("exponent too large (max 1000)")
            if left != 0 and abs(left) != 1 and right > 0:
                if right * math.log10(abs(left)) > 308:
                    raise ToolError("result would overflow")
            try:
                return float(left ** right)
            except (OverflowError, ZeroDivisionError, ValueError) as exc:
                raise ToolError(f"invalid power: {exc}") from exc
        op = _CALC_BINOPS.get(type(node.op))
        if op is None:
            raise ToolError(f"operator not allowed: {type(node.op).__name__}")
        try:
            return float(op(left, right))
        except ZeroDivisionError as exc:
            raise ToolError("division by zero") from exc
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ToolError("only plain function calls are allowed")
        func = _CALC_FUNCTIONS.get(node.func.id)
        if func is None:
            raise ToolError(f"unknown function: {node.func.id!r} "
                            f"(allowed: {', '.join(sorted(_CALC_FUNCTIONS))})")
        values = [_calc_eval(arg, depth + 1) for arg in node.args]
        if node.func.id == "factorial":
            if len(values) != 1 or values[0] != int(values[0]) \
                    or not 0 <= values[0] <= 170:
                raise ToolError("factorial needs an integer in [0, 170]")
            return float(math.factorial(int(values[0])))
        if node.func.id == "gcd":
            if len(values) != 2 or any(v != int(v) for v in values):
                raise ToolError("gcd needs two integers")
            return float(math.gcd(int(values[0]), int(values[1])))
        try:
            return float(func(*values))
        except (ValueError, OverflowError, TypeError) as exc:
            raise ToolError(f"{node.func.id}(): {exc}") from exc
    raise ToolError(f"syntax not allowed: {type(node).__name__}")

def _calculator(args: dict[str, Any]) -> dict[str, Any]:
    expression = args["expression"]
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"invalid expression: {exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_CALC_NODES:
        raise ToolError("expression too complex")
    result = _calc_eval(tree)
    if not math.isfinite(result):
        raise ToolError("result is not finite")
    # Present whole numbers as ints (2+2 -> 4, not 4.0).
    value: Any = int(result) if result == int(result) and abs(result) < 1e16 \
        else result
    return {"expression": expression, "result": value}

# ---------------------------------------------------------------------------
# Time / date
# ---------------------------------------------------------------------------

def _make_current_time(clock: Callable[[], datetime]
                       ) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def current_time(args: dict[str, Any]) -> dict[str, Any]:
        tz_name = args["timezone"]
        try:
            tz = ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ToolError(f"unknown timezone: {tz_name!r}") from exc
        now = clock()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        local = now.astimezone(tz)
        if args["format"] == "human":
            rendered = local.strftime("%A %d %B %Y, %H:%M:%S %Z")
        else:
            rendered = local.isoformat(timespec="seconds")
        return {
            "timezone": tz_name,
            "datetime": rendered,
            "date": local.date().isoformat(),
            "time": local.strftime("%H:%M:%S"),
            "weekday": local.strftime("%A"),
            "utc_offset": local.strftime("%z"),
            "unix_timestamp": int(local.timestamp()),
        }
    return current_time

def _date_offset(args: dict[str, Any]) -> dict[str, Any]:
    try:
        start = date.fromisoformat(args["date"])
    except ValueError as exc:
        raise ToolError(f"invalid date (want YYYY-MM-DD): {args['date']!r}") \
            from exc
    result = start + timedelta(days=args["days"])
    return {
        "start": start.isoformat(),
        "days": args["days"],
        "result": result.isoformat(),
        "weekday": result.strftime("%A"),
    }

# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------

# category -> unit -> factor to the category's base unit
_UNIT_TABLE: dict[str, dict[str, float]] = {
    "length": {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,  # base: m
               "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344},
    "mass": {"mg": 1e-6, "g": 0.001, "kg": 1.0, "t": 1000.0,  # base: kg
             "oz": 0.028349523125, "lb": 0.45359237},
    "time": {"ms": 0.001, "s": 1.0, "min": 60.0, "h": 3600.0,  # base: s
             "day": 86400.0, "week": 604800.0},
    "data": {"B": 1.0, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12,
             "KiB": 1024.0, "MiB": 1024.0 ** 2, "GiB": 1024.0 ** 3,
             "TiB": 1024.0 ** 4},  # base: byte; decimal+binary prefixes
    "speed": {"m/s": 1.0, "km/h": 1000.0 / 3600.0,  # base: m/s
              "mph": 1609.344 / 3600.0, "kn": 1852.0 / 3600.0},
    "volume": {"ml": 0.001, "l": 1.0, "m3": 1000.0,  # base: litre
               "gal": 3.785411784, "cup": 0.2365882365},
}
_TEMPERATURE_UNITS = ("c", "f", "k")
_ALL_UNITS = tuple(sorted(
    [unit for table in _UNIT_TABLE.values() for unit in table]
    + list(_TEMPERATURE_UNITS)))

def _convert_temperature(value: float, src: str, dst: str) -> float:
    celsius = {"c": value, "f": (value - 32.0) * 5.0 / 9.0,
               "k": value - 273.15}[src]
    if celsius < -273.15:
        raise ToolError("temperature below absolute zero")
    return {"c": celsius, "f": celsius * 9.0 / 5.0 + 32.0,
            "k": celsius + 273.15}[dst]

def _unit_convert(args: dict[str, Any]) -> dict[str, Any]:
    value, src, dst = float(args["value"]), args["from_unit"], args["to_unit"]
    if src in _TEMPERATURE_UNITS or dst in _TEMPERATURE_UNITS:
        if src not in _TEMPERATURE_UNITS or dst not in _TEMPERATURE_UNITS:
            raise ToolError(f"cannot convert {src} to {dst}: different kinds")
        result = _convert_temperature(value, src, dst)
        category = "temperature"
    else:
        category = next(
            (name for name, table in _UNIT_TABLE.items() if src in table), None)
        if category is None or dst not in _UNIT_TABLE[category]:
            raise ToolError(f"cannot convert {src} to {dst}: different kinds")
        table = _UNIT_TABLE[category]
        result = value * table[src] / table[dst]
    if not math.isfinite(result):
        raise ToolError("result is not finite")
    return {"value": value, "from_unit": src, "to_unit": dst,
            "category": category, "result": result}

# ---------------------------------------------------------------------------
# Text: extractive summary + statistics, and search over given documents
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "the a an and or but if then else of at by for with about into through "
    "after over between out against during without before under around among "
    "is are was were be been being have has had do does did will would shall "
    "should can could may might must i you he she it we they this that these "
    "those as in on to from not no so than too very".split()
    + "في من إلى على أن إن ما لا لم لن هو هي كان كانت يكون هذا هذه ذلك تلك "
      "مع عند لدى بين غير كل أي كما قد لقد ثم أو بل لكن حتى إذا لو".split())

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?؟…])\s+|\n+")

def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]

def _summarize_text(args: dict[str, Any]) -> dict[str, Any]:
    text = args["text"]
    max_sentences = args["max_sentences"]
    sentences = _split_sentences(text)
    words = _WORD_RE.findall(text.lower())
    content_words = [w for w in words if w not in _STOPWORDS and len(w) > 2]
    frequencies = Counter(content_words)

    def score(sentence: str) -> float:
        tokens = [w for w in _WORD_RE.findall(sentence.lower())
                  if w in frequencies]
        if not tokens:
            return 0.0
        # Frequency mass, damped by length so long sentences don't always win.
        return sum(frequencies[w] for w in tokens) / math.sqrt(len(tokens))

    if len(sentences) <= max_sentences:
        chosen = list(range(len(sentences)))
    else:
        ranked = sorted(range(len(sentences)),
                        key=lambda i: (-score(sentences[i]), i))
        chosen = sorted(ranked[:max_sentences])
    summary = " ".join(sentences[i] for i in chosen)
    return {
        "summary": summary,
        "sentences_used": len(chosen),
        "stats": {
            "characters": len(text),
            "words": len(words),
            "sentences": len(sentences),
            "unique_words": len(set(words)),
            "avg_words_per_sentence": round(
                len(words) / len(sentences), 2) if sentences else 0,
            "reading_time_minutes": round(len(words) / 200.0, 2),
            "top_words": [w for w, _ in frequencies.most_common(10)],
        },
    }

def _search_texts(args: dict[str, Any]) -> dict[str, Any]:
    query = args["query"]
    documents: list[str] = args["documents"]
    max_results = args["max_results"]
    case_sensitive = args["case_sensitive"]
    needle = query if case_sensitive else query.lower()

    hits: list[dict[str, Any]] = []
    for index, document in enumerate(documents):
        haystack = document if case_sensitive else document.lower()
        positions: list[int] = []
        start = haystack.find(needle)
        while start != -1 and len(positions) < 1000:
            positions.append(start)
            start = haystack.find(needle, start + max(1, len(needle)))
        if not positions:
            continue
        snippets = []
        for pos in positions[:3]:
            lo = max(0, pos - 60)
            hi = min(len(document), pos + len(query) + 60)
            snippet = document[lo:hi].replace("\n", " ")
            snippets.append(("…" if lo else "") + snippet
                            + ("…" if hi < len(document) else ""))
        hits.append({"document": index, "matches": len(positions),
                     "snippets": snippets})
    hits.sort(key=lambda hit: (-hit["matches"], hit["document"]))
    return {
        "query": query,
        "documents_searched": len(documents),
        "documents_matched": len(hits),
        "results": hits[:max_results],
    }

# ---------------------------------------------------------------------------
# Files: confined to one workspace directory, traversal-proof
# ---------------------------------------------------------------------------

_MAX_FILE_BYTES = 1_000_000

class WorkspaceFiles:
    """Read/write/list inside ``root`` only.

    Paths must be relative; the fully resolved path (symlinks included)
    must stay inside the resolved root, so ``../`` and symlink escapes
    are both rejected.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve_inside(self, relative: str) -> Path:
        if not relative or "\x00" in relative:
            raise ToolError("path must be a non-empty relative path")
        candidate_input = Path(relative)
        if candidate_input.is_absolute() or candidate_input.drive:
            raise ToolError(f"absolute paths are not allowed: {relative!r}")
        resolved = (self.root / candidate_input).resolve()
        if resolved != self.root and not resolved.is_relative_to(self.root):
            raise ToolError(f"path escapes the workspace: {relative!r}")
        return resolved

    def _relative(self, path: Path) -> str:
        return str(path.relative_to(self.root)) if path != self.root else "."

    def read_file(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve_inside(args["path"])
        if not path.is_file():
            raise ToolError(f"not a file: {args['path']!r}")
        size = path.stat().st_size
        if size > _MAX_FILE_BYTES:
            raise ToolError(f"file too large: {size} bytes "
                            f"(max {_MAX_FILE_BYTES})")
        data = path.read_bytes()
        if b"\x00" in data:
            raise ToolError("binary files are not supported")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError("file is not valid UTF-8 text") from exc
        max_chars = args["max_chars"]
        return {
            "path": self._relative(path),
            "bytes": size,
            "truncated": len(text) > max_chars,
            "content": text[:max_chars],
        }

    def write_file(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve_inside(args["path"])
        if path == self.root:
            raise ToolError("path must name a file inside the workspace")
        content = args["content"]
        data = content.encode("utf-8")
        if len(data) > _MAX_FILE_BYTES:
            raise ToolError(f"content too large: {len(data)} bytes "
                            f"(max {_MAX_FILE_BYTES})")
        if path.exists() and not args["overwrite"]:
            raise ToolError(f"file exists (pass overwrite=true): "
                            f"{args['path']!r}")
        if path.is_dir():
            raise ToolError(f"path is a directory: {args['path']!r}")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Re-check after creating parents: a pre-existing symlinked parent
        # would already have been caught by resolve(), this is belt & braces.
        if not path.resolve().is_relative_to(self.root):
            raise ToolError(f"path escapes the workspace: {args['path']!r}")
        # Atomic write: temp file in the same directory, then rename.
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".cra-",
                                        suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return {"path": self._relative(path), "bytes_written": len(data)}

    def list_files(self, args: dict[str, Any]) -> dict[str, Any]:
        base = self._resolve_inside(args["subdir"])
        if not base.is_dir():
            raise ToolError(f"not a directory: {args['subdir']!r}")
        pattern = args["pattern"]
        if "/" in pattern or "\\" in pattern or ".." in pattern:
            raise ToolError("pattern must be a plain filename glob")
        iterator = base.rglob(pattern) if args["recursive"] \
            else base.glob(pattern)
        entries: list[dict[str, Any]] = []
        for entry in sorted(iterator, key=lambda p: str(p)):
            # Skip anything whose real location leaves the workspace
            # (e.g. a symlink pointing outside).
            try:
                real = entry.resolve()
            except OSError:
                continue
            if real != self.root and not real.is_relative_to(self.root):
                continue
            info: dict[str, Any] = {
                "path": self._relative(entry),
                "type": "dir" if entry.is_dir() else "file",
            }
            if entry.is_file():
                info["bytes"] = entry.stat().st_size
            entries.append(info)
            if len(entries) >= args["max_entries"]:
                break
        return {"subdir": self._relative(base), "count": len(entries),
                "entries": entries}

# ---------------------------------------------------------------------------
# URL fetching: public http/https only, injectable transport
# ---------------------------------------------------------------------------

# transport(url, timeout=..., max_bytes=...) ->
#   {"status": int, "content_type": str, "body": bytes|str}
#   or a (status, content_type, body) tuple.
Transport = Callable[..., Any]
# resolver(hostname) -> iterable of IP address strings
Resolver = Callable[[str], Iterable[str]]

_BLOCKED_HOST_SUFFIXES = (".local", ".internal", ".lan", ".home", ".corp")
_ALLOWED_CONTENT_TYPES = ("text/", "application/json", "application/xml",
                          "application/xhtml+xml", "application/javascript")

def _default_resolver(hostname: str) -> list[str]:
    infos = socket.getaddrinfo(hostname, 443, proto=socket.IPPROTO_TCP)
    return sorted({str(info[4][0]) for info in infos})

def _require_global_ip(text: str, hostname: str) -> None:
    try:
        address = ipaddress.ip_address(text)
    except ValueError as exc:
        raise ToolError(f"cannot parse address for {hostname!r}") from exc
    if not address.is_global:
        raise ToolError(f"refusing non-public address for {hostname!r}: "
                        f"{text}")

def validate_public_url(url: str,
                        resolver: Optional[Resolver] = None) -> str:
    """Validate that ``url`` is http/https to a public host; return it."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ToolError(f"only http/https URLs are allowed: {url!r}")
    if parsed.username or parsed.password:
        raise ToolError("URLs with embedded credentials are not allowed")
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise ToolError(f"URL has no host: {url!r}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ToolError(f"invalid port in URL: {url!r}") from exc
    if port is not None and port not in (80, 443):
        raise ToolError("only ports 80 and 443 are allowed")
    if hostname == "localhost" or hostname.endswith(_BLOCKED_HOST_SUFFIXES):
        raise ToolError(f"refusing internal hostname: {hostname!r}")
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        resolve = resolver if resolver is not None else _default_resolver
        try:
            addresses = list(resolve(hostname))
        except (OSError, UnicodeError) as exc:
            raise ToolError(f"cannot resolve {hostname!r}: {exc}") from exc
        if not addresses:
            raise ToolError(f"cannot resolve {hostname!r}: no addresses")
        for address in addresses:
            _require_global_ip(str(address), hostname)
    else:
        _require_global_ip(hostname, hostname)
    return url

def _make_default_transport(resolver: Optional[Resolver]) -> Transport:
    class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
            validate_public_url(newurl, resolver)
            return super().redirect_request(req, fp, code, msg, headers,
                                            newurl)

    opener = urllib.request.build_opener(_ValidatingRedirectHandler())

    def transport(url: str, *, timeout: float, max_bytes: int) -> dict[str, Any]:
        request = urllib.request.Request(url, headers={
            "User-Agent": "cra-assistant/1.0",
            "Accept": "text/html, text/plain, application/json;q=0.9, */*;q=0.1",
        })
        try:
            with opener.open(request, timeout=timeout) as response:
                body = response.read(max_bytes + 1)
                return {
                    "status": response.status,
                    "content_type": response.headers.get_content_type(),
                    "body": body,
                }
        except urllib.error.HTTPError as exc:
            return {
                "status": exc.code,
                "content_type": exc.headers.get_content_type()
                if exc.headers else "",
                "body": exc.read(max_bytes + 1),
            }
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ToolError(f"fetch failed: {exc}") from exc

    return transport

def _make_fetch_url(transport: Transport,
                    resolver: Optional[Resolver],
                    timeout_s: float) -> Callable[[dict[str, Any]], Any]:
    def fetch_url(args: dict[str, Any]) -> dict[str, Any]:
        url = validate_public_url(args["url"], resolver)
        max_chars = args["max_chars"]
        max_bytes = min(max_chars * 4, 1_000_000)
        raw = transport(url, timeout=timeout_s, max_bytes=max_bytes)
        if isinstance(raw, tuple):
            status, content_type, body = raw
        elif isinstance(raw, Mapping):
            status = int(raw.get("status", 200))
            content_type = str(raw.get("content_type", ""))
            body = raw.get("body", b"")
        else:
            raise ToolError("transport returned an unsupported result")
        if content_type and not content_type.startswith(_ALLOWED_CONTENT_TYPES):
            raise ToolError(f"unsupported content type: {content_type}")
        if isinstance(body, bytes):
            if len(body) > max_bytes:
                body = body[:max_bytes]
            text = body.decode("utf-8", errors="replace")
        else:
            text = str(body)
        return {
            "url": url,
            "status": status,
            "content_type": content_type,
            "truncated": len(text) > max_chars,
            "content": text[:max_chars],
        }
    return fetch_url

# ---------------------------------------------------------------------------
# Default registry assembly
# ---------------------------------------------------------------------------

def build_default_registry(
    workspace_root: str | Path, *,
    transport: Optional[Transport] = None,
    resolver: Optional[Resolver] = None,
    clock: Optional[Callable[[], datetime]] = None,
    audit: Optional[AuditLog] = None,
) -> ToolRegistry:
    """Build a registry with all built-in tools.

    ``workspace_root`` confines the file tools.  ``transport``/``resolver``
    are injectable for tests; ``clock`` likewise for the time tool.
    """
    files = WorkspaceFiles(workspace_root)
    fetch_timeout = 10.0
    effective_transport = transport if transport is not None \
        else _make_default_transport(resolver)
    effective_clock = clock if clock is not None \
        else (lambda: datetime.now(timezone.utc))
    registry = ToolRegistry(audit=audit)
    read, write, external = (Sensitivity.READ, Sensitivity.WRITE,
                             Sensitivity.EXTERNAL)

    def reg(name: str, description: str, sensitivity: Sensitivity,
            handler: Callable[[dict[str, Any]], Any],
            args: tuple[ArgSpec, ...] = (), timeout_s: float = 5.0,
            max_output_chars: int = 20_000) -> None:
        registry.register(ToolSpec(name, description, sensitivity, handler,
                                   args, timeout_s, max_output_chars))

    reg("calculator",
        "Evaluate an arithmetic expression safely "
        "(+ - * / // % **, sqrt/log/sin/…, constants pi/e/tau).",
        read, _calculator,
        (ArgSpec("expression", "string", max_length=500,
                 description="e.g. 'sqrt(2) * 3 + 1'"),),
        timeout_s=2.0, max_output_chars=2_000)
    reg("current_time", "Current date/time in an IANA timezone.", read,
        _make_current_time(effective_clock),
        (ArgSpec("timezone", "string", required=False, default="UTC",
                 max_length=64, description="IANA name, e.g. Europe/Rome"),
         ArgSpec("format", "string", required=False, default="iso",
                 enum=("iso", "human"))),
        timeout_s=2.0, max_output_chars=2_000)
    reg("date_offset", "Add (or subtract) days to a YYYY-MM-DD date.", read,
        _date_offset,
        (ArgSpec("date", "string", pattern=r"\d{4}-\d{2}-\d{2}"),
         ArgSpec("days", "integer", minimum=-36500, maximum=36500)),
        timeout_s=2.0, max_output_chars=2_000)
    reg("unit_convert",
        "Convert between units of length, mass, time, data, speed, "
        "volume or temperature (c/f/k). Units: " + ", ".join(_ALL_UNITS),
        read, _unit_convert,
        (ArgSpec("value", "number"),
         ArgSpec("from_unit", "string", enum=_ALL_UNITS),
         ArgSpec("to_unit", "string", enum=_ALL_UNITS)),
        timeout_s=2.0, max_output_chars=2_000)
    reg("summarize_text",
        "Extractive summary (top sentences by word frequency) plus text "
        "statistics. No model involved.", read, _summarize_text,
        (ArgSpec("text", "string", min_length=1, max_length=50_000),
         ArgSpec("max_sentences", "integer", required=False, default=3,
                 minimum=1, maximum=20)))
    reg("search_texts",
        "Search a query inside documents supplied by the caller; "
        "returns match counts and snippets.", read, _search_texts,
        (ArgSpec("query", "string", min_length=1, max_length=200),
         ArgSpec("documents", "array", items_type="string",
                 min_length=1, max_length=50),
         ArgSpec("max_results", "integer", required=False, default=5,
                 minimum=1, maximum=50),
         ArgSpec("case_sensitive", "boolean", required=False,
                 default=False)))
    reg("read_file", "Read a UTF-8 text file inside the workspace.", read,
        files.read_file,
        (ArgSpec("path", "string", min_length=1, max_length=500,
                 description="Path relative to the workspace root"),
         ArgSpec("max_chars", "integer", required=False, default=10_000,
                 minimum=100, maximum=100_000)),
        max_output_chars=110_000)
    reg("list_files", "List files/directories inside the workspace.", read,
        files.list_files,
        (ArgSpec("subdir", "string", required=False, default=".",
                 max_length=500),
         ArgSpec("pattern", "string", required=False, default="*",
                 max_length=100),
         ArgSpec("recursive", "boolean", required=False, default=False),
         ArgSpec("max_entries", "integer", required=False, default=200,
                 minimum=1, maximum=1000)),
        max_output_chars=50_000)
    reg("write_file",
        "Write a UTF-8 text file inside the workspace "
        "(atomic; refuses to overwrite unless asked).", write,
        files.write_file,
        (ArgSpec("path", "string", min_length=1, max_length=500),
         ArgSpec("content", "string", max_length=_MAX_FILE_BYTES),
         ArgSpec("overwrite", "boolean", required=False, default=False)),
        max_output_chars=2_000)
    reg("fetch_url",
        "Fetch a public http/https URL as text. Private, loopback and "
        "internal addresses are refused.", external,
        _make_fetch_url(effective_transport, resolver, fetch_timeout),
        (ArgSpec("url", "string", min_length=1, max_length=2000),
         ArgSpec("max_chars", "integer", required=False, default=10_000,
                 minimum=100, maximum=50_000)),
        timeout_s=fetch_timeout + 2.0, max_output_chars=60_000)
    return registry
