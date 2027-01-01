"""Tests for cra.agents (stdlib unittest only)."""
import json, os, sys, threading, time, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cra.agents import (  # noqa: E402
    AggregatedResult, ApprovalDecision, ApprovalDeniedError, ApprovalGate,
    Budget, BudgetExceededError, CancellationToken, CycleError, EventLog,
    EventType, MainAgent, Plan, RetryPolicy, SpecialistAgent, Task,
    TaskCancelledError, TaskStatus, ToolSpec, UnknownAgentError,
    UnknownToolError, ValidationError, aggregate_values,
    checkpoint_from_json, checkpoint_to_json,
)

def main_with(handler, name="worker", **main_kw):
    main = MainAgent(**main_kw)
    main.add_agent(name, handler)
    return main

class TestValidationAndPlanning(unittest.TestCase):
    def test_budget_and_retry_validation(self):
        for kw in ({"max_steps": 0}, {"max_seconds": -1}, {"max_tool_calls": 0}):
            with self.assertRaises(ValidationError):
                Budget(**kw)
        Budget(max_steps=None, max_seconds=None, max_tool_calls=None)
        with self.assertRaises(ValidationError):
            RetryPolicy(max_attempts=0)
        with self.assertRaises(ValidationError):
            RetryPolicy(multiplier=0.5)
        policy = RetryPolicy(max_attempts=5, base_delay=0.1, max_delay=0.25)
        self.assertEqual([policy.delay_for(i) for i in (1, 2, 3)], [0.1, 0.2, 0.25])

    def test_registries_reject_duplicates_and_unknowns(self):
        main = main_with(lambda ctx: 1)
        with self.assertRaises(ValidationError):
            main.add_agent("worker", lambda ctx: 2)
        main.register_agent(SpecialistAgent("worker", lambda ctx: 2), replace=True)
        with self.assertRaises(UnknownAgentError):
            main.agents.get("ghost")
        main.add_tool("echo", lambda x: x)
        with self.assertRaises(ValidationError):
            main.add_tool("echo", lambda x: x)
        with self.assertRaises(UnknownToolError):
            main.tools.get("ghost")
        with self.assertRaises(ValidationError):
            ToolSpec("bad", 42)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            SpecialistAgent("", lambda ctx: 1)
        self.assertTrue(main.tools.unregister("echo"))
        self.assertFalse(main.agents.unregister("ghost"))

    def test_plan_from_steps_capability_and_auto_ids(self):
        main = MainAgent()
        main.add_agent("researcher", lambda ctx: "found", capabilities=("search",))
        main.add_agent("writer", lambda ctx: ctx.input("step-1") + "!", capabilities=("write",))
        plan = main.plan("report", [
            {"capability": "search"},
            {"agent": "writer", "depends_on": ["step-1"], "budget": {"max_steps": 5},
             "retry": {"max_attempts": 2, "base_delay": 0}},
        ])
        self.assertEqual([t.id for t in plan.tasks], ["step-1", "step-2"])
        self.assertEqual(plan.tasks[1].budget.max_steps, 5)
        self.assertEqual(plan.tasks[1].retry.max_attempts, 2)
        self.assertEqual([[t.id for t in layer] for layer in plan.layers()],
                         [["step-1"], ["step-2"]])
        result = main.run_plan(plan)
        self.assertTrue(result.ok)
        self.assertEqual(result.value("step-2"), "found!")

    def test_plan_rejects_cycle_unknown_dep_agent_and_step(self):
        main = main_with(lambda ctx: 1)
        cyclic = Plan("g", [Task("a", "worker", depends_on=("b",)),
                            Task("b", "worker", depends_on=("a",))])
        with self.assertRaises(CycleError):
            main.run_plan(cyclic)
        with self.assertRaises(ValidationError):
            main.plan("g", [{"agent": "worker", "depends_on": ["nope"]}])
        with self.assertRaises(UnknownAgentError):
            main.plan("g", [{"agent": "ghost"}])
        with self.assertRaises(UnknownAgentError):
            main.plan("g", [{"capability": "fly"}])
        with self.assertRaises(ValidationError):
            main.plan("g", [{"title": "no agent"}])
        with self.assertRaises(CycleError):
            Task("x", "worker", depends_on=("x",))
        plan = Plan("g")
        plan.add_task("a", "worker")
        with self.assertRaises(ValidationError):
            plan.add_task("a", "worker")

class TestExecution(unittest.TestCase):
    def test_dag_inputs_provenance_events_and_aggregation(self):
        def handler(ctx):
            ctx.step(2)
            ctx.emit("working", n=ctx.payload.get("n"))
            base = sum(ctx.inputs.values()) if ctx.inputs else 0
            return base + ctx.payload["n"]
        main = main_with(handler)
        result = main.run_goal("sum", [
            {"id": "a", "agent": "worker", "payload": {"n": 1}},
            {"id": "b", "agent": "worker", "payload": {"n": 2}},
            {"id": "c", "agent": "worker", "payload": {"n": 10}, "depends_on": ["a", "b"]},
        ])
        self.assertEqual(result.values, {"a": 1, "b": 2, "c": 13})
        self.assertEqual(result.status, "succeeded")
        self.assertEqual(result.counts["succeeded"], 3)
        prov = result.source_of("c")
        self.assertEqual((prov.agent_name, prov.attempts, prov.steps_used), ("worker", 1, 2))
        self.assertEqual(prov.dependencies, ("a", "b"))
        types = [e.type for e in result.events]
        self.assertIn(EventType.PLAN_STARTED, types)
        self.assertEqual(types[-1], EventType.PLAN_FINISHED)
        seqs = [e.seq for e in result.events]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(len(main.events.filter(task_id="c", type=EventType.MESSAGE)), 1)

    def test_independent_tasks_run_in_parallel(self):
        barrier = threading.Barrier(3, timeout=5)
        def handler(ctx):
            barrier.wait()  # only passes if all three run concurrently
            return ctx.task.id
        main = main_with(handler, max_workers=3)
        result = main.run_goal("par", [{"id": i, "agent": "worker"} for i in "abc"])
        self.assertTrue(result.ok, result.errors)

    def test_agent_max_concurrency_and_priority_order(self):
        lock, state = threading.Lock(), {"now": 0, "peak": 0, "order": []}
        def handler(ctx):
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
                state["order"].append(ctx.task.id)
            time.sleep(0.03)
            with lock:
                state["now"] -= 1
            return 1
        main = MainAgent(max_workers=4)
        main.add_agent("solo", handler, max_concurrency=1)
        result = main.run_goal("g", [{"id": i, "agent": "solo"} for i in "abc"])
        self.assertTrue(result.ok)
        self.assertEqual(state["peak"], 1)
        state["order"].clear()
        single = MainAgent(max_workers=1)
        single.add_agent("w", handler)
        single.run_goal("g", [{"id": "low", "agent": "w", "priority": 1},
                              {"id": "high", "agent": "w", "priority": 9}])
        self.assertEqual(state["order"], ["high", "low"])

    def test_failure_skips_dependents_unless_opted_in(self):
        def handler(ctx):
            if ctx.task.id == "bad":
                raise RuntimeError("boom")
            return ctx.task.id
        main = main_with(handler)
        result = main.run_goal("g", [
            {"id": "bad", "agent": "worker"},
            {"id": "child", "agent": "worker", "depends_on": ["bad"]},
            {"id": "grandchild", "agent": "worker", "depends_on": ["child"]},
            {"id": "tough", "agent": "worker", "depends_on": ["bad"],
             "run_on_dependency_failure": True},
            {"id": "fine", "agent": "worker"},
        ])
        self.assertEqual(result.statuses["bad"], TaskStatus.FAILED)
        self.assertEqual(result.statuses["child"], TaskStatus.SKIPPED)
        self.assertEqual(result.statuses["grandchild"], TaskStatus.SKIPPED)
        self.assertEqual(result.statuses["tough"], TaskStatus.SUCCEEDED)
        self.assertEqual(result.status, "partial")
        self.assertIn("boom", result.errors["bad"])
        self.assertIn("bad", result.errors["child"])

    def test_delegate_single_task(self):
        main = main_with(lambda ctx: ctx.payload["x"] * 2)
        result = main.delegate("worker", {"x": 21})
        self.assertTrue(result.ok)
        self.assertEqual(result.value("task"), 42)

class TestRetryBudgetsCancellation(unittest.TestCase):
    def test_retry_with_backoff_eventually_succeeds(self):
        calls = {"n": 0}
        def handler(ctx):
            calls["n"] += 1
            if calls["n"] < 3:
                raise ValueError("flaky")
            return "ok"
        main = main_with(handler)
        result = main.run_goal("g", [{"id": "a", "agent": "worker",
                                      "retry": RetryPolicy(3, base_delay=0.01)}])
        self.assertEqual(result.value("a"), "ok")
        self.assertEqual(result.source_of("a").attempts, 3)
        retries = main.events.filter(type=EventType.TASK_RETRYING)
        self.assertEqual([e.data["delay"] for e in retries], [0.01, 0.02])

    def test_retry_exhaustion_and_no_retry_for_budget(self):
        main = main_with(lambda ctx: (_ for _ in ()).throw(RuntimeError("always")))
        result = main.run_goal("g", [{"id": "a", "agent": "worker",
                                      "retry": RetryPolicy(2, base_delay=0)}])
        self.assertEqual(result.source_of("a").attempts, 2)
        self.assertEqual(result.status, "failed")
        def greedy(ctx):
            for _ in range(10):
                ctx.step()
        main2 = main_with(greedy)
        result2 = main2.run_goal("g", [{"id": "a", "agent": "worker",
                                        "budget": Budget(max_steps=3),
                                        "retry": RetryPolicy(3, base_delay=0)}])
        self.assertEqual(result2.source_of("a").attempts, 1)  # budget not retried
        self.assertIn("steps budget exceeded", result2.errors["a"])
        self.assertEqual(len(main2.events.filter(type=EventType.BUDGET_EXCEEDED)), 1)

    def test_step_tool_and_time_budgets(self):
        main = main_with(lambda ctx: [ctx.call_tool("echo", i) for i in range(5)])
        main.add_tool("echo", lambda x: x)
        result = main.run_goal("g", [{"id": "a", "agent": "worker",
                                      "budget": Budget(max_tool_calls=2)}])
        self.assertIn("tool_calls budget exceeded", result.errors["a"])
        self.assertEqual(len(result.source_of("a").tool_calls), 2)
        slow = main_with(lambda ctx: ctx.sleep(5))
        result = slow.run_goal("g", [{"id": "a", "agent": "worker",
                                      "budget": Budget(max_seconds=0.05)}])
        self.assertIn("seconds budget exceeded", result.errors["a"])
        overrun = main_with(lambda ctx: time.sleep(0.08) or "late")
        result = overrun.run_goal("g", [{"id": "a", "agent": "worker",
                                         "budget": Budget(max_seconds=0.02)}])
        self.assertIn("seconds budget exceeded", result.errors["a"])

    def test_cancellation_before_and_during_run(self):
        token = CancellationToken()
        token.cancel("user stop")
        main = main_with(lambda ctx: 1)
        result = main.run_goal("g", [{"id": "a", "agent": "worker"},
                                     {"id": "b", "agent": "worker", "depends_on": ["a"]}],
                               cancellation=token)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(set(result.statuses.values()), {TaskStatus.CANCELLED})
        token2 = CancellationToken()
        def handler(ctx):
            token2.cancel("mid-run")
            ctx.sleep(5)
        main2 = main_with(handler)
        result2 = main2.run_goal("g", [{"id": "a", "agent": "worker"}], cancellation=token2)
        self.assertEqual(result2.statuses["a"], TaskStatus.CANCELLED)
        with self.assertRaises(TaskCancelledError):
            token2.raise_if_cancelled()

    def test_cancellation_during_backoff(self):
        token = CancellationToken()
        def handler(ctx):
            token.cancel("enough")
            raise ValueError("flaky")
        main = main_with(handler)
        result = main.run_goal("g", [{"id": "a", "agent": "worker",
                                      "retry": RetryPolicy(5, base_delay=5)}],
                               cancellation=token)
        self.assertEqual(result.statuses["a"], TaskStatus.CANCELLED)
        self.assertEqual(result.source_of("a").attempts, 1)

class TestApprovalGateAndTools(unittest.TestCase):
    def build(self, callback=None, **agent_kw):
        main = MainAgent(approval_callback=callback)
        main.add_tool("read", lambda: "data")
        main.add_tool("wipe", lambda: "wiped", sensitive=True)
        main.add_agent("worker", lambda ctx: ctx.call_tool(ctx.payload["tool"]), **agent_kw)
        return main

    def test_sensitive_tool_denied_without_callback(self):
        main = self.build()
        result = main.delegate("worker", {"tool": "wipe"})
        self.assertEqual(result.statuses["task"], TaskStatus.FAILED)
        self.assertIn("ApprovalDeniedError", result.errors["task"])
        record = result.source_of("task").tool_calls[0]
        self.assertTrue(record.sensitive and not record.approved and not record.ok)
        self.assertEqual(len(main.events.filter(type=EventType.APPROVAL_DENIED)), 1)
        self.assertTrue(main.delegate("worker", {"tool": "read"}).ok)

    def test_approval_callback_bool_decision_and_failure(self):
        seen = []
        def approve(request):
            seen.append(request)
            return ApprovalDecision(True, "fine", approver="human")
        main = self.build(approve)
        self.assertEqual(main.delegate("worker", {"tool": "wipe"}).value("task"), "wiped")
        self.assertEqual((seen[0].tool_name, seen[0].agent_name), ("wipe", "worker"))
        granted = main.events.filter(type=EventType.APPROVAL_GRANTED)
        self.assertEqual(granted[0].data["approver"], "human")
        denied = self.build(lambda request: False)
        self.assertFalse(denied.delegate("worker", {"tool": "wipe"}).ok)
        def explode(request):
            raise RuntimeError("approver offline")
        broken = self.build(explode)
        result = broken.delegate("worker", {"tool": "wipe"})
        self.assertIn("approval callback raised", result.errors["task"])

    def test_gate_always_require_and_allow_without_callback(self):
        gate = ApprovalGate(always_require=["read"])
        self.assertTrue(gate.needs_approval(ToolSpec("read", lambda: 1)))
        self.assertFalse(gate.needs_approval(ToolSpec("other", lambda: 1)))
        open_gate = ApprovalGate(allow_sensitive_without_callback=True)
        main = MainAgent(approval_gate=open_gate)
        main.add_tool("wipe", lambda: "wiped", sensitive=True)
        main.add_agent("worker", lambda ctx: ctx.call_tool("wipe"))
        self.assertTrue(main.delegate("worker").ok)
        with self.assertRaises(ValidationError):
            MainAgent(approval_gate=gate, approval_callback=lambda r: True)

    def test_tool_allowlist_unknown_and_tool_failure_provenance(self):
        main = self.build(allowed_tools={"read"})
        result = main.delegate("worker", {"tool": "wipe"})
        self.assertIn("not allowed", result.errors["task"])
        result = main.delegate("worker", {"tool": "ghost"})
        self.assertIn("UnknownToolError", result.errors["task"])
        main2 = MainAgent()
        main2.add_tool("explode", lambda: (_ for _ in ()).throw(KeyError("k")))
        main2.add_agent("worker", lambda ctx: ctx.call_tool("explode"))
        result2 = main2.delegate("worker")
        record = result2.source_of("task").tool_calls[0]
        self.assertTrue(record.approved and not record.ok and "KeyError" in record.error)

class TestCheckpointResume(unittest.TestCase):
    def test_checkpoint_json_and_resume_skips_succeeded(self):
        calls, failed_once = [], []
        def handler(ctx):
            calls.append(ctx.task.id)
            if ctx.task.id == "b" and not failed_once:
                failed_once.append(True)
                raise RuntimeError("first run fails")
            return ctx.task.id.upper()
        main = main_with(handler)
        plan = main.plan("goal", [{"id": "a", "agent": "worker"},
                                  {"id": "b", "agent": "worker", "depends_on": ["a"]}])
        first = main.run_plan(plan)
        self.assertEqual(first.status, "partial")
        checkpoint = checkpoint_from_json(checkpoint_to_json(main.checkpoint(plan)))
        json.dumps(checkpoint)  # plain JSON-serialisable dict
        calls.clear()
        resumed = MainAgent()
        resumed.add_agent("worker", handler)
        result = resumed.resume(checkpoint)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(calls, ["b"])  # "a" restored, not re-run
        self.assertEqual(result.values, {"a": "A", "b": "B"})
        self.assertEqual(len(resumed.events.filter(type=EventType.CHECKPOINT_RESUMED)), 1)

    def test_resume_retry_failed_false_and_bad_version(self):
        main = main_with(lambda ctx: (_ for _ in ()).throw(RuntimeError("no")))
        plan = main.plan("g", [{"id": "a", "agent": "worker"},
                               {"id": "b", "agent": "worker", "depends_on": ["a"]}])
        main.run_plan(plan)
        checkpoint = main.checkpoint(plan)
        result = main.resume(checkpoint, retry_failed=False)
        self.assertEqual(result.statuses["a"], TaskStatus.FAILED)
        self.assertEqual(result.statuses["b"], TaskStatus.SKIPPED)
        with self.assertRaises(ValidationError):
            main.resume({"version": 99, "plan": plan.to_dict()})

    def test_on_checkpoint_callback_snapshots_progress(self):
        snapshots = []
        main = main_with(lambda ctx: ctx.task.id)
        plan = main.plan("g", [{"id": "a", "agent": "worker"},
                               {"id": "b", "agent": "worker", "depends_on": ["a"]}])
        main.run_plan(plan, on_checkpoint=snapshots.append)
        self.assertEqual(len(snapshots), 2)
        first = {t["id"]: t["status"] for t in snapshots[0]["plan"]["tasks"]}
        self.assertEqual(first, {"a": "succeeded", "b": "pending"})
        self.assertEqual(snapshots[-1]["version"], 1)

    def test_running_task_checkpointed_as_pending(self):
        plan = Plan("g", [Task("a", "worker")])
        plan.tasks[0].status = TaskStatus.RUNNING
        checkpoint = MainAgent().checkpoint(plan)
        self.assertEqual(checkpoint["plan"]["tasks"][0]["status"], "pending")

class TestAggregationAndEvents(unittest.TestCase):
    def test_aggregate_strategies(self):
        values = {"a": {"x": 1, "y": 1}, "b": {"y": 2}, "c": 7}
        self.assertEqual(aggregate_values(values), values)
        self.assertEqual(aggregate_values(values, "list"), [{"x": 1, "y": 1}, {"y": 2}, 7])
        self.assertEqual(aggregate_values(values, "merge_dicts"), {"x": 1, "y": 2, "c": 7})
        self.assertEqual(aggregate_values(values, "first"), {"x": 1, "y": 1})
        self.assertIsNone(aggregate_values({}, "first"))
        with self.assertRaises(ValidationError):
            aggregate_values(values, "median")
        result = AggregatedResult("g", {"a": 1}, {})
        self.assertEqual(result.aggregate("list"), [1])
        self.assertEqual(result.to_dict()["status"], "succeeded")

    def test_event_log_round_trip_and_filters(self):
        log = EventLog()
        log.append(EventType.MESSAGE, "hi", task_id="a", agent_name="w", data={"n": 1})
        log.append(EventType.TASK_FAILED, "bad", task_id="b")
        restored = EventLog.from_dicts(log.to_dicts())
        self.assertEqual([e.seq for e in restored.snapshot()], [1, 2])
        self.assertEqual(restored.filter(task_id="a")[0].data, {"n": 1})
        event = restored.append(EventType.MESSAGE, "again")
        self.assertEqual(event.seq, 3)  # sequence continues after restore

    def test_budget_error_attributes(self):
        err = BudgetExceededError("steps", 3, 4)
        self.assertEqual((err.kind, err.limit, err.used), ("steps", 3, 4))
        self.assertIsInstance(ApprovalDeniedError("wipe", "no"), Exception)

if __name__ == "__main__":
    unittest.main(verbosity=2)
