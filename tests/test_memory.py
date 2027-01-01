"""Tests for cra.memory — run: python -m unittest tests.test_memory -v"""

import json
import tempfile
import unittest
from pathlib import Path

from cra.memory import (
    MemoryKind,
    MemoryStatus,
    MemoryStore,
    contains_secret,
    extract_memories,
    scrub_secrets,
)


class FakeClock:
    def __init__(self, start=1_700_000_000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def by_key(extracted):
    return {e.key: e for e in extracted}


class ExtractionArabicTest(unittest.TestCase):
    def test_name_and_city_in_one_message(self):
        found = by_key(extract_memories("اسمي أحمد وأنا ساكن في القاهرة"))
        self.assertEqual(found["name"].value, "أحمد")
        self.assertEqual(found["city"].value, "القاهرة")
        self.assertGreaterEqual(found["name"].confidence, 0.95)

    def test_name_not_swallowed_by_following_clause(self):
        found = by_key(extract_memories("اسمي أحمد وساكن في الجيزة"))
        self.assertEqual(found["name"].value, "أحمد")
        self.assertEqual(found["city"].value, "الجيزة")

    def test_multiword_name_and_city(self):
        found = by_key(extract_memories("اسمي أحمد وليد حسن وساكن في مدينة نصر"))
        self.assertEqual(found["name"].value, "أحمد وليد حسن")
        self.assertEqual(found["city"].value, "مدينة نصر")

    def test_preference_keeps_only_the_winner(self):
        found = extract_memories("أفضل الشاي على القهوة")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].kind, MemoryKind.PREFERENCE)
        self.assertEqual(found[0].value, "الشاي")

    def test_dislike_cancels_like_of_same_value(self):
        found = extract_memories("مش بحب السكر")
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].key.startswith("dislike:"))

    def test_like_and_dislike_different_values_coexist(self):
        found = extract_memories("بحب الشاي ومش بحب القهوة")
        keys = {e.key for e in found}
        self.assertTrue(any(k.startswith("like:") for k in keys))
        self.assertTrue(any(k.startswith("dislike:") for k in keys))

    def test_person_relation(self):
        found = by_key(extract_memories("أخويا اسمه كريم وزوجتي اسمها مريم"))
        self.assertEqual(found["person:اخويا"].value, "كريم")
        self.assertEqual(found["person:زوجتي"].value, "مريم")
        self.assertEqual(found["person:اخويا"].kind, MemoryKind.PERSON)

    def test_project(self):
        found = by_key(extract_memories("بشتغل على مشروع NCX"))
        self.assertEqual(found["project"].kind, MemoryKind.PROJECT)
        self.assertEqual(found["project"].value, "NCX")
        self.assertNotIn("job", found)  # not misread as a job

    def test_job_age_allergy_goal(self):
        found = by_key(extract_memories(
            "شغلي مهندس برمجيات وعمري 30 سنة وعندي حساسية من الفول"))
        self.assertEqual(found["job"].value, "مهندس برمجيات")
        self.assertEqual(found["age"].value, "30")
        self.assertEqual(found["allergy"].value, "الفول")
        self.assertGreaterEqual(found["allergy"].importance, 0.9)
        goal = by_key(extract_memories("هدفي أتعلم البرمجة"))
        self.assertEqual(goal["goal"].value, "أتعلم البرمجة")

    def test_origin_and_residence_are_distinct(self):
        found = by_key(extract_memories("أنا من مصر وعايش في إيطاليا"))
        self.assertEqual(found["origin"].value, "مصر")
        self.assertEqual(found["city"].value, "إيطاليا")

    def test_remember_explicit(self):
        found = extract_memories("تذكر أن اجتماعي يوم الأحد")
        self.assertEqual(len(found), 1)
        self.assertIn("الأحد", found[0].value)
        self.assertGreaterEqual(found[0].confidence, 0.95)


class ExtractionEnglishTest(unittest.TestCase):
    def test_name_city_job(self):
        found = by_key(extract_memories(
            "My name is Sara and I live in Berlin"))
        self.assertEqual(found["name"].value, "Sara")
        self.assertEqual(found["city"].value, "Berlin")
        job = by_key(extract_memories("I work as a teacher"))
        self.assertEqual(job["job"].value, "teacher")

    def test_prefer_over_and_dislike(self):
        found = extract_memories("I prefer tea over coffee")
        self.assertEqual(found[0].value, "tea")
        found = extract_memories("I don't like coffee")
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].key.startswith("dislike:"))

    def test_person_project_age_language(self):
        found = by_key(extract_memories("My brother is Karim"))
        self.assertEqual(found["person:brother"].value, "Karim")
        found = by_key(extract_memories("I'm working on a project called Atlas"))
        self.assertIn("Atlas", found["project"].value)
        found = by_key(extract_memories("I am 25 years old and I speak Arabic"))
        self.assertEqual(found["age"].value, "25")
        self.assertEqual(found["language"].value, "Arabic")


class ExtractionGuardsTest(unittest.TestCase):
    def test_questions_extract_nothing(self):
        self.assertEqual(extract_memories("إيه اسمي؟"), [])
        self.assertEqual(extract_memories("What is my name?"), [])
        self.assertEqual(extract_memories("هل أنا ساكن في القاهرة؟"), [])

    def test_empty_and_chatter_extract_nothing(self):
        self.assertEqual(extract_memories(""), [])
        self.assertEqual(extract_memories("تمام شكرا ليك"), [])
        self.assertEqual(extract_memories("ok thanks a lot"), [])

    def test_secret_bearing_sentence_skipped_but_rest_kept(self):
        found = extract_memories(
            "اسمي أحمد. كلمة السر هي hunter2xyz")
        self.assertEqual([e.key for e in found], ["name"])


class SecretScrubbingTest(unittest.TestCase):
    def test_common_key_shapes_redacted(self):
        samples = [
            "key is sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789",
            "token ghp_abcdefghijklmnopqrstuvwxyz0123456789",
            "aws AKIAIOSFODNN7EXAMPLE here",
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz",
            "password=hunter2xyz",
            "api_key: abcdef123456",
            "كلمة السر هي hunter2xyz",
            "card 4111 1111 1111 1111 end",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                clean, labels = scrub_secrets(sample)
                self.assertTrue(labels)
                self.assertIn("[REDACTED]", clean)
                self.assertTrue(contains_secret(sample))

    def test_normal_text_untouched(self):
        clean, labels = scrub_secrets("اسمي أحمد وساكن في القاهرة من 2020")
        self.assertEqual(labels, [])
        self.assertIn("أحمد", clean)

    def test_add_redacts_and_marks_metadata(self):
        store = MemoryStore()
        item = store.add("u1", "مفتاحي sk-abcdefghijklmnopqrstuvwxyz0123456789 للتجربة",
                         key="note")
        self.assertNotIn("sk-", item.text)
        self.assertIn("api_key", item.metadata["scrubbed"])

    def test_secret_only_memory_refused(self):
        store = MemoryStore()
        with self.assertRaises(ValueError):
            store.add("u1", "sk-abcdefghijklmnopqrstuvwxyz0123456789")
        self.assertEqual(store.count("u1"), 0)

    def test_learn_from_message_never_stores_secret(self):
        store = MemoryStore()
        stored = store.learn_from_message(
            "u1", "اسمي أحمد وكلمة السر هي hunter2xyz")
        self.assertTrue(all("hunter2" not in i.text for i in stored))
        exported = store.export_json("u1")
        self.assertNotIn("hunter2", exported)


class AddConflictHistoryTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.store = MemoryStore(clock=self.clock)

    def test_conflicting_value_supersedes_with_history(self):
        first = self.store.add("u1", "يسكن في القاهرة", key="city", value="القاهرة")
        self.clock.advance(60)
        second = self.store.add("u1", "يسكن في الجيزة", key="city", value="الجيزة")
        self.assertEqual(first.status, MemoryStatus.SUPERSEDED)
        self.assertEqual(first.superseded_by, second.id)
        self.assertEqual(second.supersedes, first.id)
        active = self.store.list("u1")
        self.assertEqual([i.value for i in active], ["الجيزة"])
        history = self.store.history("u1", "city")
        self.assertEqual([i.value for i in history], ["القاهرة", "الجيزة"])

    def test_restatement_reinforces_instead_of_duplicating(self):
        first = self.store.add("u1", "يسكن في القاهرة", key="city",
                               value="القاهرة", confidence=0.8)
        again = self.store.add("u1", "يسكن في القاهرة", key="city",
                               value="القاهرة", confidence=0.95)
        self.assertIs(first, again)
        self.assertEqual(self.store.count("u1", active_only=False), 1)
        self.assertEqual(first.confidence, 0.95)

    def test_different_slots_do_not_conflict(self):
        self.store.add("u1", "يحب الشاي", kind="preference",
                       key="like:الشاي", value="الشاي")
        self.store.add("u1", "يحب القهوة", kind="preference",
                       key="like:القهوة", value="القهوة")
        self.assertEqual(self.store.count("u1"), 2)

    def test_learn_then_update_via_message(self):
        self.store.learn_from_message("u1", "ساكن في القاهرة")
        self.store.learn_from_message("u1", "ساكن في الإسكندرية")
        cities = self.store.history("u1", "city")
        self.assertEqual([c.value for c in cities], ["القاهرة", "الإسكندرية"])
        self.assertEqual(self.store.count("u1"), 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.store.add("", "نص")
        with self.assertRaises(ValueError):
            self.store.add("u1", "   ")
        with self.assertRaises(ValueError):
            self.store.add("u1", "نص", ttl_seconds=-5)


class IsolationTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.alice_item = self.store.add(
            "alice", "يسكن في القاهرة", key="city", value="القاهرة")
        self.store.add("bob", "يسكن في الرياض", key="city", value="الرياض")

    def test_search_and_list_are_scoped(self):
        self.assertEqual(
            [r.item.value for r in self.store.search("alice", "يسكن")],
            ["القاهرة"])
        self.assertEqual(
            [i.value for i in self.store.list("bob")], ["الرياض"])
        self.assertEqual(self.store.search("carol", "يسكن"), [])

    def test_get_by_id_does_not_cross_users(self):
        self.assertIsNone(self.store.get("bob", self.alice_item.id))
        self.assertIsNotNone(self.store.get("alice", self.alice_item.id))

    def test_forget_user_leaves_others_intact(self):
        self.assertEqual(self.store.forget_user("alice"), 1)
        self.assertEqual(self.store.count("alice"), 0)
        self.assertEqual(self.store.count("bob"), 1)

    def test_export_is_scoped(self):
        payload = self.store.export("alice")
        self.assertEqual(len(payload["items"]), 1)
        self.assertNotIn("الرياض", json.dumps(payload, ensure_ascii=False))


class SearchRankingTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.store = MemoryStore(clock=self.clock)

    def test_value_match_outranks_text_only_match(self):
        self.store.add("u1", "زار القاهرة مرة", key="trip", value="رحلة")
        self.store.add("u1", "يسكن في القاهرة", key="city", value="القاهرة")
        results = self.store.search("u1", "القاهرة")
        self.assertEqual(results[0].item.key, "city")
        self.assertGreater(results[0].score, results[1].score)

    def test_importance_and_recency_break_ties(self):
        self.store.add("u1", "يحب الشاي", key="like:tea", value="الشاي",
                       importance=0.2)
        self.clock.advance(86400 * 90)
        self.store.add("u1", "يحب الشاي الأخضر", key="like:green",
                       value="الشاي الأخضر", importance=0.9)
        results = self.store.search("u1", "الشاي")
        self.assertEqual(results[0].item.key, "like:green")

    def test_arabic_normalization_matches_variants(self):
        self.store.add("u1", "يسكن في الإسكندرية", key="city",
                       value="الإسكندرية")
        results = self.store.search("u1", "الاسكندريه")
        self.assertEqual(len(results), 1)

    def test_no_match_and_kind_filter_and_limit(self):
        self.store.add("u1", "يسكن في القاهرة", key="city", value="القاهرة")
        self.store.add("u1", "يحب القاهرة", kind="preference",
                       key="like:cairo", value="القاهرة")
        self.assertEqual(self.store.search("u1", "طوكيو"), [])
        prefs = self.store.search("u1", "القاهرة", kind="preference")
        self.assertEqual(len(prefs), 1)
        self.assertEqual(len(self.store.search("u1", "القاهرة", limit=1)), 1)

    def test_superseded_hidden_unless_requested(self):
        self.store.add("u1", "يسكن في القاهرة", key="city", value="القاهرة")
        self.store.add("u1", "يسكن في الجيزة", key="city", value="الجيزة")
        self.assertEqual(self.store.search("u1", "القاهرة"), [])
        both = self.store.search("u1", "القاهرة", include_inactive=True)
        self.assertEqual(len(both), 1)

    def test_search_touches_access_counters(self):
        item = self.store.add("u1", "يسكن في القاهرة", key="city",
                              value="القاهرة")
        self.store.search("u1", "القاهرة")
        self.assertEqual(item.access_count, 1)
        self.assertIsNotNone(item.last_accessed_at)
        self.store.search("u1", "القاهرة", touch=False)
        self.assertEqual(item.access_count, 1)


class RecallTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.store.learn_from_message(
            "u1", "اسمي أحمد وساكن في القاهرة وبحب الشاي وأخويا اسمه كريم "
                  "وبشتغل على مشروع NCX")

    def test_recall_groups_by_kind(self):
        block = self.store.recall_for_context("u1")
        self.assertIn("أحمد", block)
        self.assertIn("الشاي", block)
        self.assertIn("كريم", block)
        self.assertIn("NCX", block)
        self.assertIn("##", block)

    def test_recall_empty_for_unknown_user(self):
        self.assertEqual(self.store.recall_for_context("nobody"), "")

    def test_recall_respects_char_budget(self):
        for i in range(30):
            self.store.add("u1", f"ملاحظة رقم {i} " + "كلام " * 20,
                           kind="note", key=f"note:{i}")
        block = self.store.recall_for_context("u1", max_items=30,
                                              max_chars=400)
        self.assertLessEqual(len(block), 400 + 60)  # heading slack

    def test_recall_with_query_prioritizes_match(self):
        block = self.store.recall_for_context("u1", "مشروع NCX", max_items=2)
        self.assertIn("NCX", block)


class ExpiryForgetTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.store = MemoryStore(clock=self.clock)

    def test_ttl_expires_lazily_and_purges(self):
        self.store.add("u1", "اجتماع بكرة", key="meeting",
                       ttl_seconds=3600)
        self.store.add("u1", "يسكن في القاهرة", key="city", value="القاهرة")
        self.clock.advance(3601)
        self.assertEqual([i.key for i in self.store.list("u1")], ["city"])
        self.assertEqual(self.store.search("u1", "اجتماع"), [])
        self.assertEqual(self.store.purge_expired("u1"), 1)
        self.assertEqual(self.store.count("u1", active_only=False), 1)

    def test_expired_slot_can_be_reused_without_superseding(self):
        old = self.store.add("u1", "يسكن في القاهرة", key="city",
                             value="القاهرة", ttl_seconds=10)
        self.clock.advance(11)
        new = self.store.add("u1", "يسكن في الجيزة", key="city",
                             value="الجيزة")
        self.assertEqual(old.status, MemoryStatus.EXPIRED)
        self.assertIsNone(new.supersedes)

    def test_forget_by_id_key_and_query(self):
        a = self.store.add("u1", "يسكن في القاهرة", key="city", value="القاهرة")
        self.store.add("u1", "يسكن في الجيزة", key="city", value="الجيزة")
        self.store.add("u1", "يحب الشاي", kind="preference",
                       key="like:tea", value="الشاي")
        self.assertEqual(self.store.forget("u1", memory_id=a.id), 1)
        self.assertEqual(self.store.forget("u1", key="city"), 1)
        self.assertEqual(self.store.forget("u1", query="الشاي"), 1)
        self.assertEqual(self.store.count("u1", active_only=False), 0)

    def test_forget_without_selector_deletes_nothing(self):
        self.store.add("u1", "يسكن في القاهرة", key="city", value="القاهرة")
        self.assertEqual(self.store.forget("u1"), 0)
        self.assertEqual(self.store.count("u1"), 1)


class ExportImportTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.store.learn_from_message("alice", "اسمي سارة وساكنة في برلين")
        self.store.add("alice", "يسكن في ميونخ", key="city", value="ميونخ")

    def test_round_trip_json(self):
        payload = self.store.export_json("alice")
        other = MemoryStore()
        imported = other.import_json("alice", payload)
        self.assertEqual(imported, 3)  # name + city v1 (superseded) + city v2
        self.assertEqual(other.count("alice"), 2)
        history = other.history("alice", "city")
        self.assertEqual([h.value for h in history], ["برلين", "ميونخ"])

    def test_import_forces_ownership_and_rescrubs(self):
        payload = self.store.export("alice")
        payload["items"].append({
            "user_id": "mallory", "kind": "fact", "key": "leak",
            "text": "مفتاح sk-abcdefghijklmnopqrstuvwxyz0123456789",
            "value": "x",
        })
        other = MemoryStore()
        other.import_data("bob", payload)
        self.assertEqual(other.count("mallory", active_only=False), 0)
        self.assertNotIn("sk-", other.export_json("bob"))

    def test_import_replace_and_bad_payloads(self):
        other = MemoryStore()
        other.add("bob", "قديم", key="old", value="قديم")
        other.import_data("bob", self.store.export("alice"), replace=True)
        self.assertEqual(other.list("bob", status=None)[0].key != "old", True)
        self.assertEqual(other.forget("bob", key="old"), 0)
        with self.assertRaises(ValueError):
            other.import_data("bob", {"nope": []})
        with self.assertRaises(ValueError):
            other.import_json("bob", "{not json")


class PersistenceTest(unittest.TestCase):
    def test_file_round_trip_and_isolation_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            store = MemoryStore(path)
            store.learn_from_message("alice", "اسمي سارة وساكنة في برلين")
            store.add("bob", "يسكن في الرياض", key="city", value="الرياض")
            self.assertTrue(path.exists())

            reopened = MemoryStore(path)
            self.assertEqual(reopened.count("alice"), 2)
            self.assertEqual(reopened.count("bob"), 1)
            self.assertEqual(
                [i.value for i in reopened.list("alice")
                 if i.key == "city"], ["برلين"])

            reopened.forget_user("alice")
            again = MemoryStore(path)
            self.assertEqual(again.count("alice"), 0)
            self.assertEqual(again.count("bob"), 1)

    def test_corrupt_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            path.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                MemoryStore(path)

    def test_stats(self):
        store = MemoryStore()
        store.learn_from_message("u1", "اسمي أحمد وبحب الشاي")
        stats = store.stats("u1")
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["by_kind"]["fact"], 1)
        self.assertEqual(stats["by_kind"]["preference"], 1)
        self.assertEqual(stats["by_status"]["active"], 2)


if __name__ == "__main__":
    unittest.main()
