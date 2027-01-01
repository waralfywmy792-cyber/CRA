"""اختبارات دمج: المسار الكامل من الرسالة للرد والأداة بالموافقة."""
import tempfile
import unittest
from pathlib import Path

from cra.app import Assistant
from cra.provider import MockProvider


class AssistantIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.assistant = Assistant(provider=MockProvider(),
                                   workspace_root=self.root)

    def test_chat_turn_learns_and_replies_in_arabic(self):
        turn = self.assistant.chat_turn("u1", "اسمي واعر وساكن في ميلانو")
        self.assertTrue(turn.reply)
        self.assertIn("name: واعر", turn.learned)
        self.assertIn("city: ميلانو", turn.learned)
        again = self.assistant.chat_turn(
            "u1", "فاكر أنا ساكن فين؟", conversation_id=turn.conversation_id)
        self.assertEqual(again.conversation_id, turn.conversation_id)

    def test_memory_isolated_between_users(self):
        self.assistant.chat_turn("u1", "اسمي واعر")
        other = self.assistant.chat_turn("u2", "اسمي ايه؟")
        self.assertEqual(other.learned, [])
        self.assertEqual(
            self.assistant.memory.recall_for_context("u2", "واعر"), "")

    def test_read_tool_runs_without_approval(self):
        outcome = self.assistant.run_tool(
            "u1", "calculator", {"expression": "2+3"})
        self.assertEqual(outcome.status, "executed")
        self.assertIn("5", outcome.output)

    def test_write_tool_requires_one_time_approval(self):
        args = {"path": "note.txt", "content": "مرحبا"}
        outcome = self.assistant.run_tool("u1", "write_file", args)
        self.assertEqual(outcome.status, "approval_required")
        self.assertFalse((Path(self.root) / "note.txt").exists())
        denied = self.assistant.run_tool(
            "u1", "write_file", args, approval_id=outcome.approval_id)
        self.assertEqual(denied.status, "denied")
        self.assistant.decide_approval("u1", outcome.approval_id, True)
        done = self.assistant.run_tool(
            "u1", "write_file", args, approval_id=outcome.approval_id)
        self.assertEqual(done.status, "executed")
        self.assertEqual((Path(self.root) / "note.txt").read_text(
            encoding="utf-8"), "مرحبا")
        reuse = self.assistant.run_tool(
            "u1", "write_file", args, approval_id=outcome.approval_id)
        self.assertEqual(reuse.status, "denied")

    def test_approval_bound_to_exact_arguments(self):
        outcome = self.assistant.run_tool(
            "u1", "write_file", {"path": "a.txt", "content": "1"})
        self.assistant.decide_approval("u1", outcome.approval_id, True)
        changed = self.assistant.run_tool(
            "u1", "write_file", {"path": "a.txt", "content": "2"},
            approval_id=outcome.approval_id)
        self.assertEqual(changed.status, "denied")
        self.assertFalse((Path(self.root) / "a.txt").exists())

    def test_other_user_cannot_use_approval(self):
        outcome = self.assistant.run_tool(
            "u1", "write_file", {"path": "b.txt", "content": "1"})
        with self.assertRaises(Exception):
            self.assistant.decide_approval("u2", outcome.approval_id, True)

    def test_delegate_to_specialist_agent(self):
        result = self.assistant.delegate("حساب", [{
            "id": "t1", "title": "اجمع", "agent": "calculator",
            "payload": {"expression": "4*5"}}])
        self.assertEqual(result["status"], "succeeded")
        self.assertIn("20", result["results"]["t1"])

    def test_status_declares_google_only_login(self):
        status = self.assistant.status()
        self.assertEqual(status["login"], "google_only")
        self.assertIn("calculator", status["tools"])

    def test_empty_message_rejected(self):
        with self.assertRaises(ValueError):
            self.assistant.chat_turn("u1", "   ")


if __name__ == "__main__":
    unittest.main()
