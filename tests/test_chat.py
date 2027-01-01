"""اختبارات نظام الشات العربي (cra/chat.py)."""

import itertools
import json
import threading
import unittest

from cra.chat import (
    DEFAULT_TITLE, ChatLimits, ChatRepository, ChatService, InMemoryRepository,
    LimitExceededError, NotFoundError, Role, ValidationError, estimate_tokens,
    generate_title, normalize_for_search,
)


def make_service(**limit_kwargs):
    ticks = itertools.count(1_700_000_000.0, 1.0)
    ids = itertools.count(1)
    limits = ChatLimits(**limit_kwargs) if limit_kwargs else None
    return ChatService(limits=limits, clock=lambda: next(ticks),
                       id_factory=lambda: f"id-{next(ids)}")


class TitleAndTokensTest(unittest.TestCase):
    def test_title_from_arabic_question(self):
        self.assertEqual(generate_title("كيف أتعلم البرمجة بسرعة؟"),
                         "كيف أتعلم البرمجة بسرعة")

    def test_title_strips_greeting_and_politeness(self):
        self.assertEqual(
            generate_title("السلام عليكم، من فضلك اشرح لي الجاذبية"),
            "اشرح لي الجاذبية")
        self.assertEqual(generate_title("مرحباً! ما هي عاصمة مصر؟"),
                         "ما هي عاصمة مصر")

    def test_title_strips_markdown_code_and_urls(self):
        title = generate_title(
            "# شرح **بايثون** https://example.com/x\n```py\nprint(1)\n```")
        self.assertIn("بايثون", title)
        self.assertNotIn("example", title)
        self.assertNotIn("#", title)

    def test_title_word_and_char_limits(self):
        title = generate_title(" ".join(["كلمة"] * 30))
        self.assertLessEqual(len(title.split()), 8)
        self.assertTrue(title.endswith("…"))
        long_word = generate_title("ا" * 200, max_chars=20)
        self.assertLessEqual(len(long_word), 21)

    def test_title_fallback(self):
        for text in ("", "   ", "؟؟؟", "```code```"):
            self.assertEqual(generate_title(text), DEFAULT_TITLE)

    def test_title_first_sentence_only(self):
        self.assertEqual(generate_title("أريد وصفة كشري. وبعدها حلوى"),
                         "أريد وصفة كشري")

    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertGreaterEqual(estimate_tokens("أ"), 1)
        self.assertLess(estimate_tokens("مرحبا"),
                        estimate_tokens("مرحبا بالعالم كله اليوم"))
        self.assertGreater(estimate_tokens("hello world"), 0)
        with self.assertRaises(ValidationError):
            estimate_tokens(None)  # type: ignore[arg-type]

    def test_normalize_for_search(self):
        self.assertEqual(normalize_for_search("الإسْلام"), "الاسلام")
        self.assertEqual(normalize_for_search("مدرسة"), "مدرسه")
        self.assertEqual(normalize_for_search("على"), "علي")
        self.assertEqual(normalize_for_search("Hello"), "hello")


class ConversationTest(unittest.TestCase):
    def setUp(self):
        self.svc = make_service()

    def test_create_defaults(self):
        conv = self.svc.create_conversation("u1")
        self.assertEqual(conv.title, DEFAULT_TITLE)
        self.assertFalse(conv.pinned or conv.archived)
        self.assertEqual(conv.message_count, 0)
        self.assertEqual(self.svc.get_conversation("u1", conv.id).id, conv.id)

    def test_create_with_system_and_first_message_titles_it(self):
        conv = self.svc.create_conversation(
            "u1", system_prompt="أنت مساعد عربي",
            first_message="اشرح لي النسبية ببساطة")
        self.assertEqual(conv.title, "اشرح لي النسبية ببساطة")
        self.assertEqual(conv.message_count, 2)
        self.assertEqual(conv.role_counts, {"system": 1, "user": 1})
        roles = [m.role for m in
                 self.svc.get_messages("u1", conv.id).items]
        self.assertEqual(roles, [Role.SYSTEM, Role.USER])

    def test_explicit_title_never_overwritten(self):
        conv = self.svc.create_conversation(
            "u1", title="عنواني", first_message="سؤال أول مهم جدًا")
        self.assertEqual(conv.title, "عنواني")
        self.svc.add_message("u1", conv.id, "user", "سؤال ثانٍ")
        self.assertEqual(self.svc.get_conversation("u1", conv.id).title,
                         "عنواني")

    def test_auto_title_waits_for_first_user_message(self):
        conv = self.svc.create_conversation("u1")
        self.svc.add_message("u1", conv.id, "assistant", "أهلًا بك")
        self.assertEqual(self.svc.get_conversation("u1", conv.id).title,
                         DEFAULT_TITLE)
        self.svc.add_message("u1", conv.id, "user", "ما أخبار الطقس اليوم؟")
        self.assertEqual(self.svc.get_conversation("u1", conv.id).title,
                         "ما أخبار الطقس اليوم")
        self.svc.add_message("u1", conv.id, "user", "موضوع آخر تمامًا هنا")
        self.assertEqual(self.svc.get_conversation("u1", conv.id).title,
                         "ما أخبار الطقس اليوم")

    def test_rename_pin_archive(self):
        conv = self.svc.create_conversation("u1", pinned=True)
        self.assertTrue(conv.pinned)
        renamed = self.svc.rename_conversation("u1", conv.id, "  عنوان   جديد ")
        self.assertEqual(renamed.title, "عنوان جديد")
        self.assertFalse(self.svc.toggle_pinned("u1", conv.id).pinned)
        self.assertTrue(self.svc.set_pinned("u1", conv.id, True).pinned)
        archived = self.svc.set_archived("u1", conv.id, True)
        self.assertTrue(archived.archived)
        self.assertFalse(archived.pinned)  # الأرشفة تلغي التثبيت
        self.assertFalse(self.svc.set_archived("u1", conv.id, False).archived)

    def test_list_filters_sort_and_pagination(self):
        ids = []
        for i in range(5):
            conv = self.svc.create_conversation("u1", title=f"موضوع {i}")
            ids.append(conv.id)
        self.svc.set_pinned("u1", ids[0], True)
        self.svc.set_archived("u1", ids[4], True)
        page = self.svc.list_conversations("u1")
        self.assertEqual(page.total, 4)               # المؤرشفة مخفية
        self.assertEqual(page.items[0].id, ids[0])    # المثبّتة أولًا
        self.assertEqual(self.svc.list_conversations(
            "u1", include_archived=True).total, 5)
        self.assertEqual([c.id for c in self.svc.list_conversations(
            "u1", only_archived=True).items], [ids[4]])
        self.assertEqual([c.id for c in self.svc.list_conversations(
            "u1", only_pinned=True).items], [ids[0]])
        found = self.svc.list_conversations("u1", title_query="موضوع ٢".replace("٢", "2"))
        self.assertEqual([c.id for c in found.items], [ids[2]])
        first = self.svc.list_conversations("u1", limit=2, offset=0)
        second = self.svc.list_conversations("u1", limit=2, offset=2)
        self.assertTrue(first.has_next and second.has_prev)
        self.assertEqual(first.page_count, 2)
        self.assertEqual(second.page_number, 2)
        self.assertFalse({c.id for c in first.items}
                         & {c.id for c in second.items})
        by_title = self.svc.list_conversations("u1", sort="title_asc")
        titles = [c.title for c in by_title.items[1:]]  # بعد المثبّتة
        self.assertEqual(titles, sorted(titles))
        with self.assertRaises(ValidationError):
            self.svc.list_conversations("u1", sort="bogus")
        with self.assertRaises(ValidationError):
            self.svc.list_conversations("u1", limit=0)
        with self.assertRaises(ValidationError):
            self.svc.list_conversations("u1", offset=-1)

    def test_delete_cascades_and_delete_archived(self):
        keep = self.svc.create_conversation("u1", first_message="ابقَ هنا")
        gone = self.svc.create_conversation("u1", first_message="احذفني الآن")
        self.svc.delete_conversation("u1", gone.id)
        with self.assertRaises(NotFoundError):
            self.svc.get_conversation("u1", gone.id)
        self.assertEqual(self.svc.search_messages("u1", "احذفني").total, 0)
        self.assertEqual(self.svc.stats("u1").conversations, 1)
        self.svc.set_archived("u1", keep.id, True)
        self.assertEqual(self.svc.delete_archived_conversations("u1"), 1)
        self.assertEqual(self.svc.stats("u1").conversations, 0)

    def test_duplicate_is_independent(self):
        conv = self.svc.create_conversation(
            "u1", system_prompt="نظام", first_message="سؤال أصلي")
        clone = self.svc.duplicate_conversation("u1", conv.id)
        self.assertNotEqual(clone.id, conv.id)
        self.assertTrue(clone.title.endswith("(نسخة)"))
        self.assertEqual(clone.message_count, 2)
        clone_msgs = self.svc.get_messages("u1", clone.id).items
        orig_msgs = self.svc.get_messages("u1", conv.id).items
        self.assertNotEqual(clone_msgs[0].id, orig_msgs[0].id)
        self.svc.add_message("u1", clone.id, "user", "رسالة في النسخة فقط")
        self.assertEqual(self.svc.get_conversation("u1", conv.id)
                         .message_count, 2)


class OwnershipTest(unittest.TestCase):
    """عزل صارم: محادثة غيرك تبدو غير موجودة في كل عملية."""

    def setUp(self):
        self.svc = make_service()
        self.conv = self.svc.create_conversation(
            "owner", system_prompt="سر", first_message="رسالة خاصة جدًا")
        self.msg = self.svc.get_messages("owner", self.conv.id).items[-1]

    def test_every_operation_rejects_other_user(self):
        svc, cid, mid = self.svc, self.conv.id, self.msg.id
        operations = [
            lambda: svc.get_conversation("intruder", cid),
            lambda: svc.rename_conversation("intruder", cid, "x"),
            lambda: svc.set_pinned("intruder", cid, True),
            lambda: svc.toggle_pinned("intruder", cid),
            lambda: svc.set_archived("intruder", cid, True),
            lambda: svc.delete_conversation("intruder", cid),
            lambda: svc.duplicate_conversation("intruder", cid),
            lambda: svc.add_message("intruder", cid, "user", "حقن"),
            lambda: svc.get_messages("intruder", cid),
            lambda: svc.get_message("intruder", cid, mid),
            lambda: svc.edit_message("intruder", cid, mid, "عبث"),
            lambda: svc.delete_message("intruder", cid, mid),
            lambda: svc.clear_messages("intruder", cid),
            lambda: svc.build_context("intruder", cid),
            lambda: svc.search_messages("intruder", "خاصة",
                                        conversation_id=cid),
            lambda: svc.export_json("intruder", cid),
            lambda: svc.export_markdown("intruder", cid),
            lambda: svc.recount("intruder", cid),
        ]
        for operation in operations:
            with self.assertRaises(NotFoundError):
                operation()
        # لم يتغير شيء عند المالك
        self.assertEqual(svc.get_conversation("owner", cid).message_count, 2)

    def test_lists_search_and_stats_are_per_user(self):
        self.svc.create_conversation("other", first_message="رسالة خاصة أيضًا")
        self.assertEqual(self.svc.list_conversations("other").total, 1)
        hits = self.svc.search_messages("other", "خاصة")
        self.assertEqual(hits.total, 1)
        self.assertNotEqual(hits.items[0].conversation_id, self.conv.id)
        self.assertEqual(self.svc.stats("other").messages, 1)
        self.assertEqual(self.svc.stats("nobody").conversations, 0)

    def test_message_from_other_conversation_not_found(self):
        other = self.svc.create_conversation("owner", first_message="أخرى")
        with self.assertRaises(NotFoundError):
            self.svc.get_message("owner", other.id, self.msg.id)


class MessageTest(unittest.TestCase):
    def setUp(self):
        self.svc = make_service()
        self.conv = self.svc.create_conversation("u1", system_prompt="نظام")

    def test_all_roles_seq_and_counters(self):
        m1 = self.svc.add_message("u1", self.conv.id, Role.USER, "سؤال")
        m2 = self.svc.add_message("u1", self.conv.id, "assistant", "جواب")
        m3 = self.svc.add_message("u1", self.conv.id, "tool", "نتيجة",
                                  tool_name="search")
        self.assertEqual([m.seq for m in (m1, m2, m3)], [2, 3, 4])
        self.assertEqual(m3.tool_name, "search")
        conv = self.svc.get_conversation("u1", self.conv.id)
        self.assertEqual(conv.message_count, 4)
        self.assertEqual(conv.role_counts,
                         {"system": 1, "user": 1, "assistant": 1, "tool": 1})
        self.assertEqual(conv.total_tokens, sum(
            m.token_estimate for m in
            self.svc.get_messages("u1", self.conv.id).items))
        self.assertEqual(m1.to_prompt(), {"role": "user", "content": "سؤال"})

    def test_pagination_after_seq_and_role_filter(self):
        for i in range(6):
            role = "user" if i % 2 == 0 else "assistant"
            self.svc.add_message("u1", self.conv.id, role, f"رسالة {i}")
        page = self.svc.get_messages("u1", self.conv.id, limit=3, offset=3)
        self.assertEqual(page.total, 7)
        self.assertEqual([m.seq for m in page.items], [4, 5, 6])
        after = self.svc.get_messages("u1", self.conv.id, after_seq=5)
        self.assertEqual([m.seq for m in after.items], [6, 7])
        users = self.svc.get_messages("u1", self.conv.id, roles=["user"])
        self.assertEqual(users.total, 3)
        self.assertTrue(all(m.role is Role.USER for m in users.items))

    def test_edit_and_delete_update_counters(self):
        msg = self.svc.add_message("u1", self.conv.id, "user", "نص قصير")
        edited = self.svc.edit_message(
            "u1", self.conv.id, msg.id, "نص أطول بكثير من السابق تمامًا")
        self.assertIsNotNone(edited.edited_at)
        self.assertGreater(edited.token_estimate, msg.token_estimate)
        conv = self.svc.get_conversation("u1", self.conv.id)
        self.assertEqual(conv.message_count, 2)
        self.svc.delete_message("u1", self.conv.id, msg.id)
        conv = self.svc.get_conversation("u1", self.conv.id)
        self.assertEqual(conv.message_count, 1)
        self.assertEqual(conv.role_counts, {"system": 1})
        with self.assertRaises(NotFoundError):
            self.svc.get_message("u1", self.conv.id, msg.id)

    def test_tool_messages_not_editable(self):
        tool = self.svc.add_message("u1", self.conv.id, "tool", "خرج",
                                    tool_name="calc")
        with self.assertRaises(ValidationError):
            self.svc.edit_message("u1", self.conv.id, tool.id, "تعديل")

    def test_clear_keeps_system_by_default(self):
        self.svc.add_message("u1", self.conv.id, "user", "واحد")
        self.svc.add_message("u1", self.conv.id, "assistant", "اثنان")
        self.assertEqual(self.svc.clear_messages("u1", self.conv.id), 2)
        remaining = self.svc.get_messages("u1", self.conv.id).items
        self.assertEqual([m.role for m in remaining], [Role.SYSTEM])
        self.assertEqual(self.svc.clear_messages(
            "u1", self.conv.id, keep_system=False), 1)
        self.assertEqual(self.svc.get_conversation("u1", self.conv.id)
                         .message_count, 0)


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.svc = make_service()
        self.conv = self.svc.create_conversation(
            "u1", system_prompt="أنت مساعد عربي مختصر")
        for i in range(10):
            role = "user" if i % 2 == 0 else "assistant"
            self.svc.add_message("u1", self.conv.id, role,
                                 f"رسالة رقم {i} " + "كلام " * 10)

    def test_full_context_when_budget_allows(self):
        window = self.svc.build_context("u1", self.conv.id, 100_000)
        self.assertEqual(len(window.messages), 11)
        self.assertFalse(window.truncated)
        self.assertEqual(window.omitted_count, 0)
        self.assertLessEqual(window.total_tokens, 100_000)
        self.assertEqual(window.to_prompt_messages()[0]["role"], "system")

    def test_trim_keeps_system_and_latest_drops_oldest(self):
        window = self.svc.build_context("u1", self.conv.id, 120)
        self.assertLessEqual(window.total_tokens, 120)
        self.assertTrue(window.truncated)
        self.assertGreater(window.omitted_count, 0)
        self.assertEqual(window.messages[0].role, Role.SYSTEM)
        self.assertIn("رقم 9", window.messages[-1].content)
        seqs = [m.seq for m in window.messages[1:]]
        self.assertEqual(seqs, list(range(seqs[0], 12)))  # لاحقة متصلة

    def test_huge_latest_message_truncated_not_stored(self):
        big = "كلمة " * 2_000
        self.svc.add_message("u1", self.conv.id, "user", big.strip())
        window = self.svc.build_context("u1", self.conv.id, 100)
        self.assertLessEqual(window.total_tokens, 100)
        self.assertTrue(window.messages[-1].content.endswith("…"))
        stored = self.svc.get_messages("u1", self.conv.id).items[-1]
        self.assertEqual(len(stored.content), len(big.strip()))

    def test_huge_system_prompt_truncated_to_budget(self):
        conv = self.svc.create_conversation(
            "u1", system_prompt="تعليمات " * 500,
            first_message="سؤال قصير")
        window = self.svc.build_context("u1", conv.id, 80)
        self.assertLessEqual(window.total_tokens, 80)
        self.assertEqual(window.messages[0].role, Role.SYSTEM)
        self.assertTrue(window.truncated)

    def test_exclude_system_and_max_messages(self):
        window = self.svc.build_context("u1", self.conv.id, 100_000,
                                        include_system=False)
        self.assertTrue(all(m.role is not Role.SYSTEM
                            for m in window.messages))
        self.assertEqual(window.omitted_count, 1)
        capped = self.svc.build_context("u1", self.conv.id, 100_000,
                                        max_messages=3)
        self.assertEqual(len(capped.messages), 3)
        self.assertEqual(capped.messages[0].role, Role.SYSTEM)
        self.assertIn("رقم 9", capped.messages[-1].content)

    def test_empty_conversation_and_invalid_budget(self):
        empty = self.svc.create_conversation("u1")
        window = self.svc.build_context("u1", empty.id, 100)
        self.assertEqual(window.messages, [])
        for bad in (0, 15, -5, 10**9, "100", True):
            with self.assertRaises(ValidationError):
                self.svc.build_context("u1", self.conv.id, bad)


class SearchExportStatsTest(unittest.TestCase):
    def setUp(self):
        self.svc = make_service()
        self.a = self.svc.create_conversation(
            "u1", system_prompt="نظام سري",
            first_message="أبحث عن الإسْلام في التاريخ")
        self.svc.add_message("u1", self.a.id, "assistant",
                             "المدرسة القديمة في القاهرة")
        self.b = self.svc.create_conversation(
            "u1", first_message="وصفة المدرسة؟ لا، وصفة كشري")
        self.svc.set_pinned("u1", self.b.id, True)
        self.svc.set_archived("u1", self.a.id, True)

    def test_search_arabic_normalization_and_snippet(self):
        hits = self.svc.search_messages("u1", "الاسلام")   # بلا همزة/تشكيل
        self.assertEqual(hits.total, 1)
        self.assertIn("الإسْلام", hits.items[0].snippet)
        self.assertEqual(hits.items[0].conversation_id, self.a.id)
        hits = self.svc.search_messages("u1", "المدرسه")   # ه بدل ة
        self.assertEqual(hits.total, 2)

    def test_search_filters_and_pagination(self):
        only_assistant = self.svc.search_messages(
            "u1", "المدرسة", role="assistant")
        self.assertEqual(only_assistant.total, 1)
        only_b = self.svc.search_messages("u1", "المدرسة",
                                          conversation_id=self.b.id)
        self.assertEqual(only_b.total, 1)
        page = self.svc.search_messages("u1", "المدرسة", limit=1)
        self.assertEqual((page.total, len(page.items)), (2, 1))
        self.assertTrue(page.has_next)
        self.assertEqual(self.svc.search_messages("u1", "غير موجود").total, 0)
        for bad in ("", "   ", None):
            with self.assertRaises(ValidationError):
                self.svc.search_messages("u1", bad)

    def test_export_markdown(self):
        md = self.svc.export_markdown("u1", self.a.id)
        self.assertTrue(md.startswith("# "))
        self.assertIn("## المستخدم", md)
        self.assertIn("## المساعد", md)
        self.assertNotIn("نظام سري", md)                  # النظام مخفي
        with_system = self.svc.export_markdown("u1", self.a.id,
                                               include_system=True)
        self.assertIn("## النظام", with_system)
        self.assertIn("نظام سري", with_system)

    def test_export_json_round_trip(self):
        data = json.loads(self.svc.export_json("u1", self.a.id))
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["conversation"]["id"], self.a.id)
        self.assertEqual([m["role"] for m in data["messages"]],
                         ["system", "user", "assistant"])
        no_system = json.loads(self.svc.export_json(
            "u1", self.a.id, include_system=False))
        self.assertEqual(len(no_system["messages"]), 2)
        self.assertEqual(self.svc.export_dict("u1", self.a.id)["messages"]
                         [1]["content"], "أبحث عن الإسْلام في التاريخ")

    def test_stats_and_recount(self):
        stats = self.svc.stats("u1")
        self.assertEqual((stats.conversations, stats.active,
                          stats.archived, stats.pinned), (2, 1, 1, 1))
        self.assertEqual(stats.messages, 4)
        self.assertEqual(stats.role_counts,
                         {"system": 1, "user": 2, "assistant": 1})
        self.assertGreater(stats.total_tokens, 0)
        self.assertEqual(stats.avg_messages_per_conversation, 2.0)
        recounted = self.svc.recount("u1", self.a.id)
        self.assertEqual(recounted.message_count, 3)
        self.assertEqual(recounted.role_counts,
                         {"system": 1, "user": 1, "assistant": 1})


class ValidationAndLimitsTest(unittest.TestCase):
    def test_invalid_inputs(self):
        svc = make_service()
        conv = svc.create_conversation("u1")
        bad_calls = [
            lambda: svc.create_conversation(""),
            lambda: svc.create_conversation(None),
            lambda: svc.create_conversation("u1", title="   "),
            lambda: svc.create_conversation("u1", metadata=[1]),
            lambda: svc.create_conversation("u1", metadata={"x": object()}),
            lambda: svc.create_conversation("u1", first_message="  "),
            lambda: svc.add_message("u1", conv.id, "bogus", "نص"),
            lambda: svc.add_message("u1", conv.id, "user", ""),
            lambda: svc.add_message("u1", conv.id, "user", None),
            lambda: svc.add_message("u1", conv.id, "user", "نص\x00خبيث"),
            lambda: svc.add_message("u1", conv.id, "user", "نص",
                                    tool_name="search"),
            lambda: svc.get_conversation("u1", ""),
            lambda: svc.get_conversation("u1", "missing-id"),
        ]
        for call in bad_calls:
            with self.assertRaises((ValidationError, NotFoundError)):
                call()

    def test_size_and_count_limits(self):
        svc = make_service(max_content_chars=10, max_title_chars=5,
                           max_conversations_per_user=2,
                           max_messages_per_conversation=2,
                           max_metadata_bytes=20)
        with self.assertRaises(LimitExceededError):
            svc.create_conversation("u1", title="عنوان طويل جدًا")
        with self.assertRaises(LimitExceededError):
            svc.create_conversation("u1", metadata={"k": "v" * 50})
        conv = svc.create_conversation("u1", first_message="قصير")
        with self.assertRaises(LimitExceededError):
            svc.add_message("u1", conv.id, "user", "نص أطول من عشرة أحرف")
        svc.add_message("u1", conv.id, "assistant", "تمام")
        with self.assertRaises(LimitExceededError):
            svc.add_message("u1", conv.id, "user", "ثالثة")
        svc.create_conversation("u2")  # حدّ لكل مستخدم على حدة
        svc.create_conversation("u1")
        with self.assertRaises(LimitExceededError):
            svc.create_conversation("u1")

    def test_invalid_limits_rejected(self):
        for kwargs in ({"max_content_chars": 0}, {"max_page_size": -1},
                       {"default_page_size": 999, "max_page_size": 10}):
            with self.assertRaises(ValidationError):
                ChatLimits(**kwargs)


class RepositoryTest(unittest.TestCase):
    def test_in_memory_satisfies_protocol_and_copies(self):
        repo = InMemoryRepository()
        self.assertIsInstance(repo, ChatRepository)
        svc = ChatService(repository=repo)
        conv = svc.create_conversation("u1", first_message="أصلية",
                                       metadata={"tags": ["أ"]})
        leaked = svc.get_conversation("u1", conv.id)
        leaked.title = "معدّلة من الخارج"
        leaked.metadata["tags"].append("ب")
        fresh = svc.get_conversation("u1", conv.id)
        self.assertNotEqual(fresh.title, "معدّلة من الخارج")
        self.assertEqual(fresh.metadata, {"tags": ["أ"]})
        msg = svc.get_messages("u1", conv.id).items[0]
        msg.content = "عبث"
        self.assertEqual(svc.get_messages("u1", conv.id).items[0].content,
                         "أصلية")

    def test_concurrent_adds_keep_seq_and_counters(self):
        svc = ChatService()
        conv = svc.create_conversation("u1")

        def worker(n):
            for i in range(25):
                svc.add_message("u1", conv.id, "user", f"عامل {n} رسالة {i}")

        threads = [threading.Thread(target=worker, args=(n,))
                   for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        messages = svc.get_messages("u1", conv.id, limit=200).items
        self.assertEqual(len(messages), 100)
        self.assertEqual([m.seq for m in messages], list(range(1, 101)))
        self.assertEqual(svc.get_conversation("u1", conv.id).message_count,
                         100)


if __name__ == "__main__":
    unittest.main()
