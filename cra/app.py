"""المدمج: يربط الدخول والشات والذاكرة والوكلاء والأدوات والموافقات.

مسار واحد حقيقي: رسالة المستخدم تُحفظ، الذاكرة تتعلم وتسترجع،
السياق يُبنى بميزانية، المزود يرد، والرد يُحفظ. الأدوات الحساسة
(كتابة/خارجية) لا تعمل إلا ببطاقة موافقة معتمدة ومستهلكة مرة واحدة
على نفس الوسائط بالضبط.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .agents import MainAgent
from .approvals import ApprovalManager
from .chat import ChatService, Role
from .memory import MemoryStore
from .provider import MockProvider, create_provider
from .tools import Sensitivity, build_default_registry

SYSTEM_PROMPT = (
    "أنت مساعد ذكاء اصطناعي عام يتكلم العربية بلهجة مصرية بسيطة ومباشرة. "
    "استخدم ذاكرة المستخدم المرفقة إن وجدت، ولا تخترع حقائق عنه، "
    "ولا تطلب مفاتيح أو كلمات سر في المحادثة أبدًا."
)


@dataclass
class TurnResult:
    conversation_id: str
    reply: str
    learned: list[str] = field(default_factory=list)
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"conversation_id": self.conversation_id, "reply": self.reply,
                "learned": self.learned, "model": self.model,
                "usage": self.usage}


@dataclass
class ToolOutcome:
    status: str  # executed | approval_required | denied | error
    tool: str
    output: str = ""
    error: str = ""
    approval_id: Optional[str] = None
    approval_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "tool": self.tool,
                "output": self.output, "error": self.error,
                "approval_id": self.approval_id,
                "approval_text": self.approval_text}


class Assistant:
    """واجهة واحدة لكل الأنظمة، قابلة للحقن بالكامل في الاختبارات."""

    def __init__(self, *, provider: Any = None, chat: ChatService | None = None,
                 memory: MemoryStore | None = None,
                 approvals: ApprovalManager | None = None,
                 tools: Any = None, agents: MainAgent | None = None,
                 workspace_root: str | Path | None = None,
                 context_token_budget: int = 6000) -> None:
        self.provider = provider or create_provider()
        self.chat = chat or ChatService()
        self.memory = memory or MemoryStore()
        self.approvals = approvals or ApprovalManager()
        root = Path(workspace_root or os.environ.get(
            "CRA_WORKSPACE", "workspace-files"))
        self.tools = tools or build_default_registry(root)
        self.agents = agents or MainAgent()
        self.context_token_budget = context_token_budget
        self._register_default_agents()

    # -- وكلاء متخصصون افتراضيون فوق الأدوات والذاكرة ------------------- #
    def _register_default_agents(self) -> None:
        def researcher(ctx: Any) -> str:
            task = ctx.task
            query = str(task.payload.get("query", task.title))
            hits = self.tools.call("search_texts", {
                "query": query,
                "texts": list(task.payload.get("texts", []))})
            return hits.output if hits.ok else hits.error

        def calculator(ctx: Any) -> str:
            task = ctx.task
            result = self.tools.call(
                "calculator",
                {"expression": str(task.payload.get("expression", "0"))})
            return result.output if result.ok else result.error

        for name, handler, caps in (
                ("researcher", researcher, ("search", "research")),
                ("calculator", calculator, ("math", "calculate"))):
            try:
                self.agents.add_agent(name, handler, capabilities=caps)
            except Exception:
                pass  # مسجل مسبقًا من المستدعي

    # -- الشات ------------------------------------------------------------ #
    def chat_turn(self, user_id: str, message: str,
                  conversation_id: Optional[str] = None) -> TurnResult:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("الرسالة فارغة")
        if conversation_id is None:
            conversation = self.chat.create_conversation(
                user_id, system_prompt=SYSTEM_PROMPT)
            conversation_id = conversation.id
        learned_items = self.memory.learn_from_message(user_id, message)
        self.chat.add_message(user_id, conversation_id, Role.USER, message)
        context = self.chat.build_context(
            user_id, conversation_id,
            token_budget=self.context_token_budget)
        messages = context.to_prompt_messages()
        recalled = self.memory.recall_for_context(user_id, message)
        if recalled:
            messages = ([messages[0]] if messages else []) + [
                {"role": "system",
                 "content": "ذاكرة المستخدم:\n" + recalled}] + messages[1:]
        result = self.provider.complete(messages)
        reply = result.content
        self.chat.add_message(user_id, conversation_id, Role.ASSISTANT, reply)
        usage = result.usage.to_dict() if hasattr(result.usage, "to_dict") \
            else dict(result.usage or {})
        return TurnResult(
            conversation_id=conversation_id, reply=reply,
            learned=[f"{i.key}: {i.value}" for i in learned_items],
            model=result.model, usage=usage)

    # -- الأدوات ببوابة الموافقات ---------------------------------------- #
    def _tool_sensitivity(self, tool: str) -> Optional[Sensitivity]:
        for spec in self.tools.describe_all():
            if spec.get("name") == tool:
                raw = str(spec.get("sensitivity", "read")).lower()
                for level in Sensitivity:
                    if level.name.lower() == raw or \
                            str(level.value).lower() == raw:
                        return level
                return Sensitivity.READ
        return None

    def run_tool(self, user_id: str, tool: str,
                 arguments: Mapping[str, Any] | None = None, *,
                 approval_id: Optional[str] = None) -> ToolOutcome:
        args = dict(arguments or {})
        sensitivity = self._tool_sensitivity(tool)
        if sensitivity is None:
            result = self.tools.call(tool, args)
            return ToolOutcome("error", tool, error=result.error)
        if sensitivity is Sensitivity.READ:
            result = self.tools.call(tool, args)
            return ToolOutcome("executed" if result.ok else "error", tool,
                               output=result.output, error=result.error)
        target = str(args.get("path") or args.get("url") or tool)
        if approval_id is None:
            card = self.approvals.request(
                user_id, f"tool:{tool}", target,
                f"تشغيل أداة {tool} بوسائط محددة",
                ["لن يعمل أي إجراء آخر غير هذه الأداة بهذه الوسائط",
                 "لن تُستخدم الموافقة مرة ثانية"],
                arguments=args, risk="high")
            if card.status.value == "approved":  # قاعدة سماح ضيقة
                approval_id = card.approval_id
            else:
                return ToolOutcome(
                    "approval_required", tool, approval_id=card.approval_id,
                    approval_text=card.render_text())
        try:
            self.approvals.consume(user_id, approval_id, f"tool:{tool}",
                                   target, args)
        except Exception as exc:
            return ToolOutcome("denied", tool, error=str(exc),
                               approval_id=approval_id)
        result = self.tools.call(
            tool, args,
            allow_write=sensitivity is Sensitivity.WRITE,
            allow_external=sensitivity is Sensitivity.EXTERNAL)
        return ToolOutcome("executed" if result.ok else "error", tool,
                           output=result.output, error=result.error,
                           approval_id=approval_id)

    def decide_approval(self, user_id: str, approval_id: str,
                        approve: bool) -> dict[str, Any]:
        card = (self.approvals.approve(user_id, approval_id) if approve
                else self.approvals.deny(user_id, approval_id))
        return {"id": card.approval_id, "status": card.status.value,
                "text": card.render_text()}

    # -- تفويض الوكلاء --------------------------------------------------- #
    def delegate(self, goal: str,
                 steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        run = self.agents.run_goal(goal, steps)
        return {"goal": goal, "status": run.status,
                "results": dict(run.values), "errors": run.errors}

    def status(self) -> dict[str, Any]:
        health = self.provider.health() \
            if hasattr(self.provider, "health") else {}
        return {"ok": True, "provider": health,
                "tools": [t.get("name") for t in self.tools.describe_all()],
                "login": "google_only"}


def build_assistant(**kwargs: Any) -> Assistant:
    return Assistant(**kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="cra")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="تشغيل خادم HTTP")
    serve.add_argument("--host", default=os.environ.get("CRA_HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int,
                       default=int(os.environ.get("CRA_PORT", "8000")))
    serve.add_argument("--db", default=os.environ.get("CRA_DB_PATH", "cra.db"))
    demo = sub.add_parser("demo", help="تجربة محلية بالمزود التجريبي")
    demo.add_argument("message", nargs="?", default="السلام عليكم")
    args = parser.parse_args(argv)
    if args.command == "demo":
        assistant = Assistant(provider=MockProvider())
        print(assistant.chat_turn("demo-user", args.message).reply)
        return 0
    from .server import ServerConfig, create_server
    from .storage import Database
    server = create_server(ServerConfig(
        database=Database(args.db), host=args.host, port=args.port,
        secure_cookie=os.environ.get("CRA_SECURE_COOKIE") == "1"))
    print(f"CRA يعمل على http://{args.host}:{args.port} "
          "(تسجيل الدخول بجوجل فقط)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
