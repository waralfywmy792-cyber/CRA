"""Original multi-agent orchestration system (Python 3.11+, stdlib only).

A main agent plans work as a DAG of tasks and delegates each task to a
registered specialist; independent tasks run in parallel on a thread pool.
Every task has step/time/tool budgets, cooperative cancellation, retry
with exponential backoff, checkpoint/resume via a plain dict, and an
approval gate for sensitive tools.  Results carry provenance and every
action lands in a thread-safe event log.  No system commands are ever
executed: tools are plain callables registered by the host application.
"""
from __future__ import annotations

import copy, enum, json, random, threading, time, uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

__all__ = ["AgentError", "ValidationError", "CycleError", "UnknownAgentError",
    "UnknownToolError", "BudgetExceededError", "ApprovalDeniedError",
    "TaskCancelledError", "TaskStatus", "EventType",
    "Budget", "RetryPolicy", "ToolSpec", "ToolRegistry", "ApprovalRequest",
    "ApprovalDecision", "ApprovalGate", "Event", "EventLog",
    "CancellationToken", "ToolCallRecord", "TaskContext", "SpecialistAgent",
    "AgentRegistry", "Task", "Plan", "Provenance", "AggregatedResult",
    "MainAgent", "aggregate_values", "checkpoint_to_json", "checkpoint_from_json"]

CHECKPOINT_VERSION = 1

# Errors

class AgentError(Exception):
    """Base class for every error raised by this module."""

class ValidationError(AgentError, ValueError):
    """A plan, task, agent, tool or policy was malformed."""

class CycleError(ValidationError):
    """The task dependency graph contains a cycle."""

class UnknownAgentError(AgentError, KeyError):
    """A task references an agent that is not registered."""

class UnknownToolError(AgentError, KeyError):
    """A task tried to call a tool that is not registered / not allowed."""

class BudgetExceededError(AgentError):
    """A task exceeded its step, time or tool-call budget."""

    def __init__(self, kind: str, limit: Any, used: Any) -> None:
        super().__init__(f"{kind} budget exceeded: used {used}, limit {limit}")
        self.kind = kind
        self.limit = limit
        self.used = used

class ApprovalDeniedError(AgentError):
    """The approval gate refused a sensitive tool call."""

    def __init__(self, tool_name: str, reason: str = "") -> None:
        super().__init__(f"approval denied for tool {tool_name!r}: {reason}".rstrip(": "))
        self.tool_name = tool_name
        self.reason = reason

class TaskCancelledError(AgentError):
    """Raised inside a task when its cancellation token fires."""

# Small value objects

class TaskStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in (TaskStatus.SUCCEEDED, TaskStatus.FAILED,
                        TaskStatus.SKIPPED, TaskStatus.CANCELLED)

class EventType(str, enum.Enum):
    PLAN_STARTED = "plan_started"
    PLAN_FINISHED = "plan_finished"
    TASK_SCHEDULED = "task_scheduled"
    TASK_STARTED = "task_started"
    TASK_SUCCEEDED = "task_succeeded"
    TASK_FAILED = "task_failed"
    TASK_RETRYING = "task_retrying"
    TASK_SKIPPED = "task_skipped"
    TASK_CANCELLED = "task_cancelled"
    TOOL_CALLED = "tool_called"
    TOOL_DENIED = "tool_denied"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_GRANTED = "approval_granted"
    APPROVAL_DENIED = "approval_denied"
    BUDGET_EXCEEDED = "budget_exceeded"
    CHECKPOINT_CREATED = "checkpoint_created"
    CHECKPOINT_RESUMED = "checkpoint_resumed"
    MESSAGE = "message"

def _check_positive(name: str, value: Optional[float]) -> None:
    if value is not None and value <= 0:
        raise ValidationError(f"{name} must be positive or None, got {value!r}")

@dataclass(frozen=True)
class Budget:
    """Per-task limits.  ``None`` means unlimited for that dimension.

    Steps and tool calls accumulate across retry attempts; the time limit
    applies to each attempt separately (a thread cannot be killed safely,
    so time is enforced cooperatively via the task context and checked
    again when the handler returns).
    """

    max_steps: Optional[int] = 100
    max_seconds: Optional[float] = 60.0
    max_tool_calls: Optional[int] = 50

    def __post_init__(self) -> None:
        _check_positive("max_steps", self.max_steps)
        _check_positive("max_seconds", self.max_seconds)
        _check_positive("max_tool_calls", self.max_tool_calls)

    def to_dict(self) -> dict[str, Any]:
        return {"max_steps": self.max_steps, "max_seconds": self.max_seconds,
                "max_tool_calls": self.max_tool_calls}

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> Optional["Budget"]:
        if data is None:
            return None
        return cls(max_steps=data.get("max_steps", 100),
                   max_seconds=data.get("max_seconds", 60.0),
                   max_tool_calls=data.get("max_tool_calls", 50))

@dataclass(frozen=True)
class RetryPolicy:
    """Exponential-backoff retry policy for a task."""

    max_attempts: int = 1
    base_delay: float = 0.1
    max_delay: float = 5.0
    multiplier: float = 2.0
    jitter: float = 0.0
    # Budget/approval/cancellation failures are not retried unless opted in.
    retry_budget_errors: bool = False

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValidationError("max_attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < 0 or self.jitter < 0:
            raise ValidationError("delays and jitter must be >= 0")
        if self.multiplier < 1:
            raise ValidationError("multiplier must be >= 1")

    def delay_for(self, attempt: int) -> float:
        """Delay before retry number ``attempt`` (1-based: first retry)."""
        delay = min(self.max_delay, self.base_delay * self.multiplier ** (attempt - 1))
        if self.jitter:
            delay += random.uniform(0, self.jitter)
        return delay

    def should_retry(self, exc: BaseException, attempt: int) -> bool:
        if attempt >= self.max_attempts:
            return False
        if isinstance(exc, (TaskCancelledError, ApprovalDeniedError)):
            return False
        if isinstance(exc, BudgetExceededError) and not self.retry_budget_errors:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {"max_attempts": self.max_attempts, "base_delay": self.base_delay,
                "max_delay": self.max_delay, "multiplier": self.multiplier,
                "jitter": self.jitter, "retry_budget_errors": self.retry_budget_errors}

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> Optional["RetryPolicy"]:
        if data is None:
            return None
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})

# Tools and the approval gate

@dataclass(frozen=True)
class ToolSpec:
    """A callable a specialist may invoke through its task context."""

    name: str
    func: Callable[..., Any]
    description: str = ""
    sensitive: bool = False
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValidationError("tool name must be non-empty")
        if not callable(self.func):
            raise ValidationError(f"tool {self.name!r} func is not callable")

class ToolRegistry:
    """Thread-safe registry of tools available to agents."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._lock = threading.Lock()

    def register(self, tool: ToolSpec, *, replace: bool = False) -> ToolSpec:
        with self._lock:
            if tool.name in self._tools and not replace:
                raise ValidationError(f"tool {tool.name!r} already registered")
            self._tools[tool.name] = tool
        return tool

    def add(self, name: str, func: Callable[..., Any], *, description: str = "",
            sensitive: bool = False, tags: Iterable[str] = (),
            replace: bool = False) -> ToolSpec:
        return self.register(ToolSpec(name, func, description, sensitive,
                                      tuple(tags)), replace=replace)

    def unregister(self, name: str) -> bool:
        with self._lock:
            return self._tools.pop(name, None) is not None

    def get(self, name: str) -> ToolSpec:
        with self._lock:
            tool = self._tools.get(name)
        if tool is None:
            raise UnknownToolError(f"unknown tool {name!r}")
        return tool

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._tools

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._tools)

    def all(self) -> list[ToolSpec]:
        with self._lock:
            return [self._tools[n] for n in sorted(self._tools)]

@dataclass(frozen=True)
class ApprovalRequest:
    tool_name: str
    agent_name: str
    task_id: str
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""

@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    reason: str = ""
    approver: str = ""

ApprovalCallback = Callable[[ApprovalRequest], "bool | ApprovalDecision"]

class ApprovalGate:
    """Decides whether a sensitive tool call may proceed.

    The host injects ``callback`` (e.g. asking a human).  Without a
    callback, sensitive tools are denied (fail closed) unless
    ``allow_sensitive_without_callback`` is explicitly enabled.  A
    callback that raises is treated as a denial.  Non-sensitive tools
    pass freely unless named in ``always_require``.
    """

    def __init__(self, callback: Optional[ApprovalCallback] = None, *,
                 always_require: Iterable[str] = (),
                 allow_sensitive_without_callback: bool = False) -> None:
        self._callback = callback
        self._always_require = frozenset(always_require)
        self._allow_without = allow_sensitive_without_callback

    def needs_approval(self, tool: ToolSpec) -> bool:
        return tool.sensitive or tool.name in self._always_require

    def decide(self, tool: ToolSpec, request: ApprovalRequest) -> ApprovalDecision:
        if not self.needs_approval(tool):
            return ApprovalDecision(True, "not sensitive")
        if self._callback is None:
            if self._allow_without:
                return ApprovalDecision(True, "allowed without callback")
            return ApprovalDecision(False, "no approval callback configured")
        try:
            outcome = self._callback(request)
        except Exception as exc:  # fail closed
            return ApprovalDecision(False, f"approval callback raised: {exc!r}")
        if isinstance(outcome, ApprovalDecision):
            return outcome
        return ApprovalDecision(bool(outcome),
                                "" if outcome else "denied by approver")

# Event log and cancellation

@dataclass(frozen=True)
class Event:
    seq: int
    type: EventType
    message: str
    task_id: Optional[str] = None
    agent_name: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    data: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "type": self.type.value, "message": self.message,
                "task_id": self.task_id, "agent_name": self.agent_name,
                "timestamp": self.timestamp, "data": dict(self.data)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Event":
        return cls(seq=int(data["seq"]), type=EventType(data["type"]),
                   message=str(data.get("message", "")),
                   task_id=data.get("task_id"), agent_name=data.get("agent_name"),
                   timestamp=float(data.get("timestamp", 0.0)),
                   data=dict(data.get("data") or {}))

class EventLog:
    """Append-only, thread-safe log with monotonic sequence numbers."""

    def __init__(self, events: Iterable[Event] = ()) -> None:
        self._events: list[Event] = list(events)
        self._seq = max((e.seq for e in self._events), default=0)
        self._lock = threading.Lock()

    def append(self, type: EventType, message: str, *,
               task_id: Optional[str] = None, agent_name: Optional[str] = None,
               data: Optional[Mapping[str, Any]] = None) -> Event:
        with self._lock:
            self._seq += 1
            event = Event(self._seq, type, message, task_id, agent_name,
                          time.time(), dict(data or {}))
            self._events.append(event)
            return event

    def snapshot(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    def filter(self, *, type: Optional[EventType] = None,
               task_id: Optional[str] = None,
               agent_name: Optional[str] = None) -> list[Event]:
        return [e for e in self.snapshot()
                if (type is None or e.type is type)
                and (task_id is None or e.task_id == task_id)
                and (agent_name is None or e.agent_name == agent_name)]

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    def to_dicts(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.snapshot()]

    @classmethod
    def from_dicts(cls, dicts: Iterable[Mapping[str, Any]]) -> "EventLog":
        return cls(Event.from_dict(d) for d in dicts)

class CancellationToken:
    """Cooperative cancellation shared by a whole plan run."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason = ""
        self._lock = threading.Lock()

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            if not self._event.is_set():
                self._reason = reason
                self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise TaskCancelledError(self._reason or "cancelled")

    def wait(self, timeout: float) -> bool:
        """Sleep up to ``timeout``; return True if cancellation arrived."""
        return self._event.wait(timeout)

# Task context: what a specialist handler receives

@dataclass
class ToolCallRecord:
    tool_name: str
    sensitive: bool
    approved: bool
    ok: bool
    duration: float
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"tool_name": self.tool_name, "sensitive": self.sensitive,
                "approved": self.approved, "ok": self.ok,
                "duration": self.duration, "error": self.error}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ToolCallRecord":
        return cls(str(data["tool_name"]), bool(data.get("sensitive")),
                   bool(data.get("approved")), bool(data.get("ok")),
                   float(data.get("duration", 0.0)), str(data.get("error", "")))

class _BudgetTracker:
    """Cumulative step/tool counters shared across a task's attempts."""

    def __init__(self, budget: Budget) -> None:
        self.budget = budget
        self.steps = 0
        self.tool_calls = 0
        self.tool_records: list[ToolCallRecord] = []
        self._lock = threading.Lock()

    def add_steps(self, n: int) -> int:
        with self._lock:
            self.steps += n
            used = self.steps
        limit = self.budget.max_steps
        if limit is not None and used > limit:
            raise BudgetExceededError("steps", limit, used)
        return used

    def add_tool_call(self) -> int:
        with self._lock:
            self.tool_calls += 1
            used = self.tool_calls
        limit = self.budget.max_tool_calls
        if limit is not None and used > limit:
            raise BudgetExceededError("tool_calls", limit, used)
        return used

class TaskContext:
    """Handle passed to a specialist handler for one attempt of one task."""

    def __init__(self, *, task: "Task", agent: "SpecialistAgent",
                 inputs: Mapping[str, Any], tools: ToolRegistry,
                 gate: ApprovalGate, events: EventLog,
                 cancellation: CancellationToken, tracker: _BudgetTracker,
                 attempt: int) -> None:
        self.task = task
        self.agent = agent
        self.payload: Mapping[str, Any] = task.payload
        self.inputs: dict[str, Any] = dict(inputs)
        self.attempt = attempt
        self._tools = tools
        self._gate = gate
        self._events = events
        self._cancellation = cancellation
        self._tracker = tracker
        self._started = time.monotonic()

    # -- introspection -------------------------------------------------
    @property
    def budget(self) -> Budget:
        return self._tracker.budget

    @property
    def steps_used(self) -> int:
        return self._tracker.steps

    @property
    def tool_calls_used(self) -> int:
        return self._tracker.tool_calls

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._started

    @property
    def remaining_seconds(self) -> Optional[float]:
        limit = self.budget.max_seconds
        return None if limit is None else max(0.0, limit - self.elapsed)

    def input(self, task_id: str, default: Any = None) -> Any:
        return self.inputs.get(task_id, default)

    # -- cooperative checks ---------------------------------------------
    def check(self) -> None:
        """Raise if cancelled or past this attempt's time budget."""
        self._cancellation.raise_if_cancelled()
        limit = self.budget.max_seconds
        if limit is not None and self.elapsed > limit:
            raise BudgetExceededError("seconds", limit, round(self.elapsed, 6))

    def step(self, n: int = 1) -> int:
        """Count ``n`` work steps against the budget; also checks time."""
        if n < 1:
            raise ValidationError("step count must be >= 1")
        self.check()
        return self._tracker.add_steps(n)

    def sleep(self, seconds: float) -> None:
        """Interruptible sleep that honours cancellation and deadline."""
        if seconds < 0:
            raise ValidationError("sleep seconds must be >= 0")
        deadline = self.remaining_seconds
        wait_for = seconds if deadline is None else min(seconds, deadline)
        if self._cancellation.wait(wait_for):
            self._cancellation.raise_if_cancelled()
        self.check()

    def emit(self, message: str, **data: Any) -> Event:
        return self._events.append(EventType.MESSAGE, message,
                                   task_id=self.task.id,
                                   agent_name=self.agent.name, data=data)

    # -- tools -----------------------------------------------------------
    def call_tool(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Call a registered tool, enforcing allowlist/budget/approval."""
        self.check()
        tool = self._tools.get(name)  # raises UnknownToolError
        if self.agent.allowed_tools is not None and name not in self.agent.allowed_tools:
            raise UnknownToolError(
                f"tool {name!r} is not allowed for agent {self.agent.name!r}")
        self._tracker.add_tool_call()
        request = ApprovalRequest(name, self.agent.name, self.task.id,
                                  args, dict(kwargs), tool.description)
        if self._gate.needs_approval(tool):
            self._events.append(EventType.APPROVAL_REQUESTED,
                                f"approval requested for {name}",
                                task_id=self.task.id, agent_name=self.agent.name)
        decision = self._gate.decide(tool, request)
        if not decision.approved:
            self._tracker.tool_records.append(
                ToolCallRecord(name, tool.sensitive, False, False, 0.0,
                               decision.reason))
            self._events.append(EventType.APPROVAL_DENIED,
                                f"approval denied for {name}: {decision.reason}",
                                task_id=self.task.id, agent_name=self.agent.name)
            self._events.append(EventType.TOOL_DENIED, f"tool {name} denied",
                                task_id=self.task.id, agent_name=self.agent.name)
            raise ApprovalDeniedError(name, decision.reason)
        if self._gate.needs_approval(tool):
            self._events.append(EventType.APPROVAL_GRANTED,
                                f"approval granted for {name}",
                                task_id=self.task.id, agent_name=self.agent.name,
                                data={"approver": decision.approver})
        started = time.monotonic()
        try:
            result = tool.func(*args, **kwargs)
        except Exception as exc:
            self._tracker.tool_records.append(
                ToolCallRecord(name, tool.sensitive, True, False,
                               time.monotonic() - started, repr(exc)))
            self._events.append(EventType.TOOL_CALLED, f"tool {name} failed",
                                task_id=self.task.id, agent_name=self.agent.name,
                                data={"error": repr(exc)})
            raise
        self._tracker.tool_records.append(
            ToolCallRecord(name, tool.sensitive, True, True,
                           time.monotonic() - started))
        self._events.append(EventType.TOOL_CALLED, f"tool {name} called",
                            task_id=self.task.id, agent_name=self.agent.name)
        self.check()
        return result

# Specialist agents and their registry

Handler = Callable[[TaskContext], Any]

@dataclass(frozen=True)
class SpecialistAgent:
    """A named specialist the main agent can delegate tasks to."""

    name: str
    handler: Handler
    description: str = ""
    capabilities: tuple[str, ...] = ()
    allowed_tools: Optional[frozenset[str]] = None  # None = all tools
    default_budget: Optional[Budget] = None
    default_retry: Optional[RetryPolicy] = None
    max_concurrency: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValidationError("agent name must be non-empty")
        if not callable(self.handler):
            raise ValidationError(f"agent {self.name!r} handler is not callable")
        _check_positive("max_concurrency", self.max_concurrency)
        if self.allowed_tools is not None and not isinstance(self.allowed_tools, frozenset):
            object.__setattr__(self, "allowed_tools", frozenset(self.allowed_tools))
        if not isinstance(self.capabilities, tuple):
            object.__setattr__(self, "capabilities", tuple(self.capabilities))

class AgentRegistry:
    """Thread-safe registry of specialist agents."""

    def __init__(self) -> None:
        self._agents: dict[str, SpecialistAgent] = {}
        self._lock = threading.Lock()

    def register(self, agent: SpecialistAgent, *, replace: bool = False) -> SpecialistAgent:
        with self._lock:
            if agent.name in self._agents and not replace:
                raise ValidationError(f"agent {agent.name!r} already registered")
            self._agents[agent.name] = agent
        return agent

    def add(self, name: str, handler: Handler, **kwargs: Any) -> SpecialistAgent:
        return self.register(SpecialistAgent(name, handler, **kwargs))

    def unregister(self, name: str) -> bool:
        with self._lock:
            return self._agents.pop(name, None) is not None

    def get(self, name: str) -> SpecialistAgent:
        with self._lock:
            agent = self._agents.get(name)
        if agent is None:
            raise UnknownAgentError(f"unknown agent {name!r}")
        return agent

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._agents

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._agents)

    def all(self) -> list[SpecialistAgent]:
        with self._lock:
            return [self._agents[n] for n in sorted(self._agents)]

    def find_by_capability(self, capability: str) -> list[SpecialistAgent]:
        return [a for a in self.all() if capability in a.capabilities]

    def pick_by_capability(self, capability: str) -> SpecialistAgent:
        matches = self.find_by_capability(capability)
        if not matches:
            raise UnknownAgentError(f"no agent with capability {capability!r}")
        return matches[0]

# Tasks and plans (the DAG)

@dataclass
class Task:
    """One unit of delegated work inside a plan."""

    id: str
    agent_name: str
    title: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    budget: Optional[Budget] = None
    retry: Optional[RetryPolicy] = None
    priority: int = 0
    run_on_dependency_failure: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    # Runtime state (mutated by the executor / restored from checkpoints).
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: str = ""
    attempts: int = 0
    duration: float = 0.0

    def __post_init__(self) -> None:
        if not self.id or not str(self.id).strip():
            raise ValidationError("task id must be non-empty")
        if not self.agent_name:
            raise ValidationError(f"task {self.id!r} has no agent")
        self.depends_on = tuple(self.depends_on)
        if self.id in self.depends_on:
            raise CycleError(f"task {self.id!r} depends on itself")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValidationError(f"task {self.id!r} has duplicate dependencies")
        if not self.title:
            self.title = self.id

    def reset(self) -> None:
        self.status = TaskStatus.PENDING
        self.result = None
        self.error = ""
        self.attempts = 0
        self.duration = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "agent_name": self.agent_name, "title": self.title,
            "payload": copy.deepcopy(self.payload),
            "depends_on": list(self.depends_on),
            "budget": self.budget.to_dict() if self.budget else None,
            "retry": self.retry.to_dict() if self.retry else None,
            "priority": self.priority,
            "run_on_dependency_failure": self.run_on_dependency_failure,
            "metadata": copy.deepcopy(self.metadata),
            "status": self.status.value,
            "result": copy.deepcopy(self.result),
            "error": self.error, "attempts": self.attempts,
            "duration": self.duration,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Task":
        task = cls(
            id=str(data["id"]), agent_name=str(data["agent_name"]),
            title=str(data.get("title", "")),
            payload=dict(data.get("payload") or {}),
            depends_on=tuple(data.get("depends_on") or ()),
            budget=Budget.from_dict(data.get("budget")),
            retry=RetryPolicy.from_dict(data.get("retry")),
            priority=int(data.get("priority", 0)),
            run_on_dependency_failure=bool(data.get("run_on_dependency_failure")),
            metadata=dict(data.get("metadata") or {}),
        )
        task.status = TaskStatus(data.get("status", "pending"))
        task.result = copy.deepcopy(data.get("result"))
        task.error = str(data.get("error", ""))
        task.attempts = int(data.get("attempts", 0))
        task.duration = float(data.get("duration", 0.0))
        return task

class Plan:
    """A DAG of tasks aimed at one goal."""

    def __init__(self, goal: str = "", tasks: Iterable[Task] = ()) -> None:
        self.goal = goal
        self.id = uuid.uuid4().hex[:12]
        self._tasks: dict[str, Task] = {}
        self._order: list[str] = []
        for task in tasks:
            self.add(task)

    def add(self, task: Task) -> Task:
        if task.id in self._tasks:
            raise ValidationError(f"duplicate task id {task.id!r}")
        self._tasks[task.id] = task
        self._order.append(task.id)
        return task

    def add_task(self, id: str, agent_name: str, **kwargs: Any) -> Task:
        return self.add(Task(id=id, agent_name=agent_name, **kwargs))

    def get(self, task_id: str) -> Task:
        try:
            return self._tasks[task_id]
        except KeyError:
            raise ValidationError(f"unknown task {task_id!r}") from None

    def __contains__(self, task_id: object) -> bool:
        return task_id in self._tasks

    def __len__(self) -> int:
        return len(self._tasks)

    @property
    def tasks(self) -> list[Task]:
        return [self._tasks[i] for i in self._order]

    def validate(self, registry: Optional[AgentRegistry] = None) -> None:
        """Check unknown dependencies/agents and detect cycles."""
        for task in self.tasks:
            for dep in task.depends_on:
                if dep not in self._tasks:
                    raise ValidationError(
                        f"task {task.id!r} depends on unknown task {dep!r}")
            if registry is not None and task.agent_name not in registry:
                raise UnknownAgentError(
                    f"task {task.id!r} uses unregistered agent {task.agent_name!r}")
        self.layers()  # raises CycleError

    def layers(self) -> list[list[Task]]:
        """Topological layers: tasks in one layer may run in parallel."""
        remaining = {t.id: set(t.depends_on) for t in self.tasks}
        done: set[str] = set()
        layers: list[list[Task]] = []
        while remaining:
            ready = [tid for tid in self._order
                     if tid in remaining and remaining[tid] <= done]
            if not ready:
                raise CycleError(
                    f"dependency cycle among tasks: {sorted(remaining)}")
            layers.append([self._tasks[tid] for tid in ready])
            done.update(ready)
            for tid in ready:
                del remaining[tid]
        return layers

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "goal": self.goal,
                "tasks": [t.to_dict() for t in self.tasks]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Plan":
        plan = cls(str(data.get("goal", "")),
                   [Task.from_dict(t) for t in data.get("tasks", [])])
        if data.get("id"):
            plan.id = str(data["id"])
        return plan

# Provenance and aggregated results

@dataclass
class Provenance:
    """Where one task result came from and what it cost."""

    task_id: str
    agent_name: str
    status: TaskStatus
    attempts: int = 0
    steps_used: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    dependencies: tuple[str, ...] = ()
    duration: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "agent_name": self.agent_name,
                "status": self.status.value, "attempts": self.attempts,
                "steps_used": self.steps_used,
                "tool_calls": [r.to_dict() for r in self.tool_calls],
                "dependencies": list(self.dependencies),
                "duration": self.duration, "error": self.error}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Provenance":
        return cls(task_id=str(data["task_id"]),
                   agent_name=str(data["agent_name"]),
                   status=TaskStatus(data.get("status", "pending")),
                   attempts=int(data.get("attempts", 0)),
                   steps_used=int(data.get("steps_used", 0)),
                   tool_calls=[ToolCallRecord.from_dict(r)
                               for r in data.get("tool_calls", [])],
                   dependencies=tuple(data.get("dependencies") or ()),
                   duration=float(data.get("duration", 0.0)),
                   error=str(data.get("error", "")))

def aggregate_values(values: Mapping[str, Any], strategy: str = "collect") -> Any:
    """Combine successful task values.

    ``collect`` -> dict as-is; ``list`` -> values in mapping order;
    ``merge_dicts`` -> shallow-merged dicts (later wins, non-dicts are
    kept under their task id); ``first`` -> first value or None.
    """
    if strategy == "collect":
        return dict(values)
    if strategy == "list":
        return list(values.values())
    if strategy == "first":
        return next(iter(values.values()), None)
    if strategy == "merge_dicts":
        merged: dict[str, Any] = {}
        for key, value in values.items():
            if isinstance(value, Mapping):
                merged.update(value)
            else:
                merged[key] = value
        return merged
    raise ValidationError(f"unknown aggregation strategy {strategy!r}")

@dataclass
class AggregatedResult:
    """Outcome of a whole plan run, with per-task provenance."""

    goal: str
    values: dict[str, Any]                 # task_id -> result (succeeded only)
    provenance: dict[str, Provenance]      # task_id -> provenance (all tasks)
    events: list[Event] = field(default_factory=list)
    duration: float = 0.0
    cancelled: bool = False

    @property
    def statuses(self) -> dict[str, TaskStatus]:
        return {tid: p.status for tid, p in self.provenance.items()}

    @property
    def errors(self) -> dict[str, str]:
        return {tid: p.error for tid, p in self.provenance.items() if p.error}

    @property
    def counts(self) -> dict[str, int]:
        out = {s.value: 0 for s in TaskStatus}
        for p in self.provenance.values():
            out[p.status.value] += 1
        return out

    @property
    def ok(self) -> bool:
        return all(p.status is TaskStatus.SUCCEEDED
                   for p in self.provenance.values())

    @property
    def status(self) -> str:
        if self.cancelled:
            return "cancelled"
        if self.ok:
            return "succeeded"
        if self.values:
            return "partial"
        return "failed"

    def value(self, task_id: str, default: Any = None) -> Any:
        return self.values.get(task_id, default)

    def aggregate(self, strategy: str = "collect") -> Any:
        return aggregate_values(self.values, strategy)

    def source_of(self, task_id: str) -> Optional[Provenance]:
        return self.provenance.get(task_id)

    def to_dict(self) -> dict[str, Any]:
        return {"goal": self.goal, "status": self.status, "ok": self.ok,
                "values": copy.deepcopy(self.values),
                "provenance": {k: v.to_dict() for k, v in self.provenance.items()},
                "counts": self.counts, "duration": self.duration,
                "cancelled": self.cancelled}

# The main agent: planning, delegation, execution, checkpoint / resume

class MainAgent:
    """Plans goals into task DAGs and delegates them to specialists."""

    def __init__(self, name: str = "main", *,
                 agents: Optional[AgentRegistry] = None,
                 tools: Optional[ToolRegistry] = None,
                 approval_gate: Optional[ApprovalGate] = None,
                 approval_callback: Optional[ApprovalCallback] = None,
                 events: Optional[EventLog] = None,
                 max_workers: int = 4,
                 default_budget: Optional[Budget] = None,
                 default_retry: Optional[RetryPolicy] = None) -> None:
        if max_workers < 1:
            raise ValidationError("max_workers must be >= 1")
        self.name = name
        self.agents = agents or AgentRegistry()
        self.tools = tools or ToolRegistry()
        if approval_gate is not None and approval_callback is not None:
            raise ValidationError("pass approval_gate or approval_callback, not both")
        self.gate = approval_gate or ApprovalGate(approval_callback)
        self.events = events or EventLog()
        self.max_workers = max_workers
        self.default_budget = default_budget or Budget()
        self.default_retry = default_retry or RetryPolicy()

    # -- registration conveniences ---------------------------------------
    def register_agent(self, agent: SpecialistAgent, *, replace: bool = False) -> SpecialistAgent:
        return self.agents.register(agent, replace=replace)

    def add_agent(self, name: str, handler: Handler, **kwargs: Any) -> SpecialistAgent:
        return self.agents.add(name, handler, **kwargs)

    def register_tool(self, tool: ToolSpec, *, replace: bool = False) -> ToolSpec:
        return self.tools.register(tool, replace=replace)

    def add_tool(self, name: str, func: Callable[..., Any], **kwargs: Any) -> ToolSpec:
        return self.tools.add(name, func, **kwargs)

    # -- planning ---------------------------------------------------------
    def plan(self, goal: str, steps: Sequence[Mapping[str, Any]]) -> Plan:
        """Build a validated plan from declarative step dicts.

        Each step: ``id`` (optional, auto ``step-N``), ``agent`` or
        ``capability``, ``title``, ``payload``, ``depends_on``,
        ``priority``, ``budget`` (Budget or dict), ``retry`` (RetryPolicy
        or dict), ``run_on_dependency_failure``, ``metadata``.
        """
        plan = Plan(goal)
        for index, step in enumerate(steps, start=1):
            task_id = str(step.get("id") or f"step-{index}")
            agent_name = step.get("agent") or step.get("agent_name")
            if not agent_name:
                capability = step.get("capability")
                if not capability:
                    raise ValidationError(
                        f"step {task_id!r} needs 'agent' or 'capability'")
                agent_name = self.agents.pick_by_capability(str(capability)).name
            budget = step.get("budget")
            if isinstance(budget, Mapping):
                budget = Budget.from_dict(budget)
            retry = step.get("retry")
            if isinstance(retry, Mapping):
                retry = RetryPolicy.from_dict(retry)
            plan.add(Task(
                id=task_id, agent_name=str(agent_name),
                title=str(step.get("title", "")),
                payload=dict(step.get("payload") or {}),
                depends_on=tuple(step.get("depends_on") or ()),
                budget=budget, retry=retry,
                priority=int(step.get("priority", 0)),
                run_on_dependency_failure=bool(
                    step.get("run_on_dependency_failure", False)),
                metadata=dict(step.get("metadata") or {}),
            ))
        plan.validate(self.agents)
        return plan

    def run_goal(self, goal: str, steps: Sequence[Mapping[str, Any]], *,
                 cancellation: Optional[CancellationToken] = None) -> AggregatedResult:
        return self.run_plan(self.plan(goal, steps), cancellation=cancellation)

    def delegate(self, agent_name: str, payload: Optional[Mapping[str, Any]] = None,
                 *, title: str = "", budget: Optional[Budget] = None,
                 retry: Optional[RetryPolicy] = None,
                 cancellation: Optional[CancellationToken] = None) -> AggregatedResult:
        """Run a single delegated task and return its aggregated result."""
        plan = Plan(title or f"delegate to {agent_name}")
        plan.add(Task(id="task", agent_name=agent_name, title=title,
                      payload=dict(payload or {}), budget=budget, retry=retry))
        return self.run_plan(plan, cancellation=cancellation)

    # -- execution ---------------------------------------------------------
    def run_plan(self, plan: Plan, *,
                 cancellation: Optional[CancellationToken] = None,
                 on_checkpoint: Optional[Callable[[dict[str, Any]], None]] = None,
                 ) -> AggregatedResult:
        """Execute every pending task of ``plan`` respecting the DAG.

        Already-succeeded tasks (e.g. restored from a checkpoint) are
        kept as-is and their results feed their dependents.  Independent
        ready tasks run in parallel up to ``max_workers`` and each
        agent's ``max_concurrency``; higher ``priority`` runs first.
        """
        plan.validate(self.agents)
        token = cancellation or CancellationToken()
        started = time.monotonic()
        provenance: dict[str, Provenance] = {}
        for task in plan.tasks:
            if task.status.is_terminal:
                provenance[task.id] = Provenance(
                    task.id, task.agent_name, task.status,
                    attempts=task.attempts, dependencies=task.depends_on,
                    duration=task.duration, error=task.error)
            elif task.status is TaskStatus.RUNNING:
                task.status = TaskStatus.PENDING
        self.events.append(EventType.PLAN_STARTED,
                           f"plan started: {plan.goal or plan.id}",
                           data={"tasks": len(plan), "goal": plan.goal})
        running: dict[Any, Task] = {}
        running_per_agent: dict[str, int] = {}
        order = {t.id: i for i, t in enumerate(plan.tasks)}

        def deps_state(task: Task) -> str:
            states = [plan.get(d).status for d in task.depends_on]
            if all(s is TaskStatus.SUCCEEDED for s in states):
                return "ready"
            if any(s in (TaskStatus.FAILED, TaskStatus.SKIPPED,
                         TaskStatus.CANCELLED) for s in states):
                return "ready" if task.run_on_dependency_failure else "blocked"
            return "waiting"

        with ThreadPoolExecutor(max_workers=self.max_workers,
                                thread_name_prefix="cra-agent") as pool:
            while True:
                if token.is_cancelled:
                    for task in plan.tasks:
                        if task.status is TaskStatus.PENDING:
                            task.status = TaskStatus.CANCELLED
                            task.error = token.reason or "cancelled"
                            provenance[task.id] = self._provenance(task, None)
                            self.events.append(
                                EventType.TASK_CANCELLED,
                                f"task {task.id} cancelled before start",
                                task_id=task.id, agent_name=task.agent_name)
                # Skip tasks whose dependencies failed (cascade).
                changed = True
                while changed:
                    changed = False
                    for task in plan.tasks:
                        if (task.status is TaskStatus.PENDING
                                and deps_state(task) == "blocked"):
                            task.status = TaskStatus.SKIPPED
                            bad = [d for d in task.depends_on
                                   if plan.get(d).status is not TaskStatus.SUCCEEDED]
                            task.error = f"dependency did not succeed: {bad}"
                            provenance[task.id] = self._provenance(task, None)
                            self.events.append(
                                EventType.TASK_SKIPPED,
                                f"task {task.id} skipped: {task.error}",
                                task_id=task.id, agent_name=task.agent_name)
                            changed = True
                # Schedule ready tasks while slots are free.
                ready = [t for t in plan.tasks
                         if t.status is TaskStatus.PENDING
                         and deps_state(t) == "ready"
                         and not token.is_cancelled]
                ready.sort(key=lambda t: (-t.priority, order[t.id]))
                for task in ready:
                    if len(running) >= self.max_workers:
                        break
                    agent = self.agents.get(task.agent_name)
                    limit = agent.max_concurrency
                    if limit is not None and running_per_agent.get(agent.name, 0) >= limit:
                        continue
                    task.status = TaskStatus.RUNNING
                    running_per_agent[agent.name] = running_per_agent.get(agent.name, 0) + 1
                    self.events.append(EventType.TASK_SCHEDULED,
                                       f"task {task.id} scheduled on {agent.name}",
                                       task_id=task.id, agent_name=agent.name)
                    future = pool.submit(self._run_task, plan, task, agent, token)
                    running[future] = task
                if not running:
                    if all(t.status.is_terminal for t in plan.tasks):
                        break
                    # Nothing runnable but non-terminal tasks remain: only
                    # possible if validation was bypassed; fail loudly.
                    stuck = [t.id for t in plan.tasks if not t.status.is_terminal]
                    raise AgentError(f"scheduler deadlock, stuck tasks: {stuck}")
                done, _ = wait(running, timeout=0.05,
                               return_when=FIRST_COMPLETED)
                for future in done:
                    task = running.pop(future)
                    running_per_agent[task.agent_name] -= 1
                    provenance[task.id] = future.result()
                    if on_checkpoint is not None:
                        on_checkpoint(self.checkpoint(plan, provenance))
        values = {t.id: t.result for t in plan.tasks
                  if t.status is TaskStatus.SUCCEEDED}
        result = AggregatedResult(
            goal=plan.goal, values=values, provenance=provenance,
            events=self.events.snapshot(),
            duration=time.monotonic() - started,
            cancelled=token.is_cancelled)
        self.events.append(EventType.PLAN_FINISHED,
                           f"plan finished: {result.status}",
                           data={"counts": result.counts, "goal": plan.goal})
        result.events = self.events.snapshot()
        return result

    def _provenance(self, task: Task, tracker: Optional[_BudgetTracker]) -> Provenance:
        return Provenance(
            task_id=task.id, agent_name=task.agent_name, status=task.status,
            attempts=task.attempts,
            steps_used=tracker.steps if tracker else 0,
            tool_calls=list(tracker.tool_records) if tracker else [],
            dependencies=task.depends_on, duration=task.duration,
            error=task.error)

    def _run_task(self, plan: Plan, task: Task, agent: SpecialistAgent,
                  token: CancellationToken) -> Provenance:
        budget = task.budget or agent.default_budget or self.default_budget
        retry = task.retry or agent.default_retry or self.default_retry
        tracker = _BudgetTracker(budget)
        inputs = {dep: plan.get(dep).result for dep in task.depends_on
                  if plan.get(dep).status is TaskStatus.SUCCEEDED}
        started = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            task.attempts = attempt
            ctx = TaskContext(task=task, agent=agent, inputs=inputs,
                              tools=self.tools, gate=self.gate,
                              events=self.events, cancellation=token,
                              tracker=tracker, attempt=attempt)
            self.events.append(EventType.TASK_STARTED,
                               f"task {task.id} attempt {attempt} on {agent.name}",
                               task_id=task.id, agent_name=agent.name,
                               data={"attempt": attempt})
            try:
                token.raise_if_cancelled()
                value = agent.handler(ctx)
                ctx.check()  # time budget also enforced on return
            except TaskCancelledError as exc:
                task.status = TaskStatus.CANCELLED
                task.error = str(exc)
                task.duration = time.monotonic() - started
                self.events.append(EventType.TASK_CANCELLED,
                                   f"task {task.id} cancelled",
                                   task_id=task.id, agent_name=agent.name)
                return self._provenance(task, tracker)
            except Exception as exc:
                if isinstance(exc, BudgetExceededError):
                    self.events.append(EventType.BUDGET_EXCEEDED, str(exc),
                                       task_id=task.id, agent_name=agent.name,
                                       data={"kind": exc.kind})
                if retry.should_retry(exc, attempt):
                    delay = retry.delay_for(attempt)
                    self.events.append(
                        EventType.TASK_RETRYING,
                        f"task {task.id} attempt {attempt} failed ({exc!r}); "
                        f"retrying in {delay:.3f}s",
                        task_id=task.id, agent_name=agent.name,
                        data={"attempt": attempt, "delay": delay,
                              "error": repr(exc)})
                    if token.wait(delay):
                        task.status = TaskStatus.CANCELLED
                        task.error = token.reason or "cancelled"
                        task.duration = time.monotonic() - started
                        self.events.append(EventType.TASK_CANCELLED,
                                           f"task {task.id} cancelled during backoff",
                                           task_id=task.id, agent_name=agent.name)
                        return self._provenance(task, tracker)
                    continue
                task.status = TaskStatus.FAILED
                task.error = f"{type(exc).__name__}: {exc}"
                task.duration = time.monotonic() - started
                self.events.append(EventType.TASK_FAILED,
                                   f"task {task.id} failed: {task.error}",
                                   task_id=task.id, agent_name=agent.name,
                                   data={"attempts": attempt})
                return self._provenance(task, tracker)
            task.status = TaskStatus.SUCCEEDED
            task.result = value
            task.error = ""
            task.duration = time.monotonic() - started
            self.events.append(EventType.TASK_SUCCEEDED,
                               f"task {task.id} succeeded",
                               task_id=task.id, agent_name=agent.name,
                               data={"attempts": attempt,
                                     "steps": tracker.steps,
                                     "tool_calls": tracker.tool_calls})
            return self._provenance(task, tracker)

    # -- checkpoint / resume ----------------------------------------------
    def checkpoint(self, plan: Plan,
                   provenance: Optional[Mapping[str, Provenance]] = None,
                   ) -> dict[str, Any]:
        """Snapshot a plan (state, results, provenance, events) as a dict.

        The dict is JSON-serialisable whenever payloads/results are.
        Running tasks are recorded as pending so they re-run on resume.
        """
        data = plan.to_dict()
        for task_dict in data["tasks"]:
            if task_dict["status"] == TaskStatus.RUNNING.value:
                task_dict["status"] = TaskStatus.PENDING.value
        snapshot = {
            "version": CHECKPOINT_VERSION,
            "created_at": time.time(),
            "main_agent": self.name,
            "plan": data,
            "provenance": {k: v.to_dict() for k, v in (provenance or {}).items()},
            "events": self.events.to_dicts(),
        }
        self.events.append(EventType.CHECKPOINT_CREATED,
                           f"checkpoint created for plan {plan.id}",
                           data={"tasks": len(plan)})
        return snapshot

    def resume(self, checkpoint: Mapping[str, Any], *,
               cancellation: Optional[CancellationToken] = None,
               retry_failed: bool = True,
               on_checkpoint: Optional[Callable[[dict[str, Any]], None]] = None,
               ) -> AggregatedResult:
        """Resume from a checkpoint dict produced by :meth:`checkpoint`.

        Succeeded tasks keep their results and are not re-run; running /
        pending / cancelled / skipped tasks run again; failed tasks run
        again only when ``retry_failed`` is true.
        """
        if int(checkpoint.get("version", 0)) != CHECKPOINT_VERSION:
            raise ValidationError(
                f"unsupported checkpoint version {checkpoint.get('version')!r}")
        plan = Plan.from_dict(checkpoint["plan"])  # type: ignore[arg-type]
        for task in plan.tasks:
            if task.status is TaskStatus.SUCCEEDED:
                continue
            if task.status is TaskStatus.FAILED and not retry_failed:
                continue
            task.reset()
        # Restore the prior event history so the log stays continuous.
        prior = checkpoint.get("events") or []
        if prior and len(self.events) == 0:
            self.events = EventLog.from_dicts(prior)  # type: ignore[arg-type]
        self.events.append(EventType.CHECKPOINT_RESUMED,
                           f"resuming plan {plan.id}",
                           data={"goal": plan.goal, "retry_failed": retry_failed})
        result = self.run_plan(plan, cancellation=cancellation,
                               on_checkpoint=on_checkpoint)
        # Merge provenance of tasks kept from the checkpoint (tool history).
        saved = checkpoint.get("provenance") or {}
        for task_id, prov_dict in saved.items():  # type: ignore[union-attr]
            current = result.provenance.get(task_id)
            if current is not None and current.status is TaskStatus.SUCCEEDED \
                    and not current.tool_calls:
                restored = Provenance.from_dict(prov_dict)  # type: ignore[arg-type]
                if restored.status is TaskStatus.SUCCEEDED:
                    result.provenance[task_id] = restored
        return result

def checkpoint_to_json(checkpoint: Mapping[str, Any]) -> str:
    """Serialise a checkpoint dict to JSON (payloads/results must allow it)."""
    return json.dumps(checkpoint, ensure_ascii=False, sort_keys=True)

def checkpoint_from_json(text: str) -> dict[str, Any]:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValidationError("checkpoint JSON must be an object")
    return data
