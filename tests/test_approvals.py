"""Tests for cra.approvals -- run: python3 -m unittest discover -s tests -v"""

import copy
import sys
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cra.approvals import (  # noqa: E402
    AlreadyConsumed, AlreadyDecided, ApprovalExpired, ApprovalManager,
    ApprovalNotFound, ApprovalStatus, FingerprintMismatch, InvalidState,
    RiskLevel, RuleNotFound, SensitiveAction, ValidationError,
    action_fingerprint, canonical_encode,
)

USER = "user-1"
OTHER = "user-2"


class FakeClock:
    def __init__(self, start=1_700_000_000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_action(**overrides):
    fields = dict(
        user_id=USER, action="send_email", target="boss@example.com",
        effect="يرسل إيميل واحدًا بالمحتوى المعروض",
        will_not_happen=("لن يرسل لأي شخص آخر", "لن يرفق ملفات"),
        arguments={"subject": "تقرير", "count": 1},
        risk=RiskLevel.MEDIUM, reversible=False,
    )
    fields.update(overrides)
    return SensitiveAction(**fields)


class ApprovalTestCase(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.mgr = ApprovalManager(clock=self.clock, default_ttl_seconds=300)

    def request(self, **overrides):
        ttl = overrides.pop("ttl_seconds", None)
        return self.mgr.request_approval(make_action(**overrides),
                                         ttl_seconds=ttl)

    def approved_card(self, **overrides):
        card = self.request(**overrides)
        return self.mgr.approve(USER, card.approval_id)

    def consume(self, card, **overrides):
        args = {"subject": "تقرير", "count": 1}
        args.update(overrides.pop("arguments", {}))
        return self.mgr.consume(
            overrides.pop("user_id", USER), card.approval_id,
            overrides.pop("action", "send_email"),
            overrides.pop("target", "boss@example.com"), args)


class TestCardAndLifecycle(ApprovalTestCase):
    def test_card_shows_action_target_effect_and_will_not(self):
        card = self.request()
        text = card.render_text()
        for fragment in ("send_email", "boss@example.com",
                         "يرسل إيميل واحدًا", "لن يرسل لأي شخص آخر",
                         "لن يرفق ملفات", "pending"):
            self.assertIn(fragment, text)
        self.assertEqual(card.status, ApprovalStatus.PENDING)
        self.assertEqual(card.expires_at - card.created_at, 300)

    def test_happy_path_approve_then_consume_once(self):
        card = self.approved_card()
        receipt = self.consume(card)
        self.assertEqual(receipt.approval_id, card.approval_id)
        self.assertEqual(receipt.fingerprint, card.fingerprint)
        stored = self.mgr.get_card(USER, card.approval_id)
        self.assertEqual(stored.status, ApprovalStatus.CONSUMED)
        self.assertIsNotNone(stored.consumed_at)

    def test_second_consume_is_rejected(self):
        card = self.approved_card()
        self.consume(card)
        with self.assertRaises(AlreadyConsumed):
            self.consume(card)

    def test_consume_while_pending_rejected_and_card_survives(self):
        card = self.request()
        with self.assertRaises(InvalidState):
            self.consume(card)
        self.mgr.approve(USER, card.approval_id)
        self.consume(card)  # still usable after the premature attempt

    def test_denied_card_cannot_be_consumed_or_approved(self):
        card = self.request()
        denied = self.mgr.deny(USER, card.approval_id, reason="لا")
        self.assertEqual(denied.status, ApprovalStatus.DENIED)
        self.assertEqual(denied.decision_reason, "لا")
        with self.assertRaises(InvalidState):
            self.consume(card)
        with self.assertRaises(AlreadyDecided):
            self.mgr.approve(USER, card.approval_id)

    def test_double_approve_and_deny_after_approve_rejected(self):
        card = self.approved_card()
        with self.assertRaises(AlreadyDecided):
            self.mgr.approve(USER, card.approval_id)
        with self.assertRaises(AlreadyDecided):
            self.mgr.deny(USER, card.approval_id)

    def test_revoke_approved_card_blocks_consumption(self):
        card = self.approved_card()
        revoked = self.mgr.revoke_approval(USER, card.approval_id)
        self.assertEqual(revoked.status, ApprovalStatus.DENIED)
        with self.assertRaises(InvalidState):
            self.consume(card)

    def test_revoke_consumed_card_rejected(self):
        card = self.approved_card()
        self.consume(card)
        with self.assertRaises(AlreadyConsumed):
            self.mgr.revoke_approval(USER, card.approval_id)

    def test_request_convenience_wrapper(self):
        card = self.mgr.request(
            USER, "delete_file", "/tmp/x.txt", "يحذف الملف",
            ["لن يحذف غيره"], arguments={"force": True}, risk="high")
        self.assertEqual(card.risk, RiskLevel.HIGH)
        self.mgr.approve(USER, card.approval_id)
        receipt = self.mgr.consume(USER, card.approval_id, "delete_file",
                                   "/tmp/x.txt", {"force": True})
        self.assertEqual(receipt.action, "delete_file")

    def test_execute_guarded_runs_once_and_spends_on_failure(self):
        card = self.approved_card()
        calls = []
        result = self.mgr.execute_guarded(
            USER, card.approval_id, "send_email", "boss@example.com",
            {"subject": "تقرير", "count": 1}, lambda: calls.append(1) or "done")
        self.assertEqual((result, calls), ("done", [1]))
        card2 = self.approved_card()
        def boom():
            raise RuntimeError("smtp down")
        with self.assertRaises(RuntimeError):
            self.mgr.execute_guarded(
                USER, card2.approval_id, "send_email", "boss@example.com",
                {"subject": "تقرير", "count": 1}, boom)
        with self.assertRaises(AlreadyConsumed):  # retry needs fresh approval
            self.consume(card2)

    def test_returned_card_is_a_copy(self):
        card = self.request()
        card.status = ApprovalStatus.APPROVED  # tampering with the copy...
        card.arguments["count"] = 999
        stored = self.mgr.get_card(USER, card.approval_id)
        self.assertEqual(stored.status, ApprovalStatus.PENDING)  # ...no effect
        self.assertEqual(stored.arguments["count"], 1)


class TestFingerprintBinding(ApprovalTestCase):
    def test_any_argument_change_invalidates(self):
        card = self.approved_card()
        with self.assertRaises(FingerprintMismatch):
            self.consume(card, arguments={"count": 2})
        with self.assertRaises(FingerprintMismatch):
            self.consume(card, arguments={"subject": "آخر"})
        # mismatch does not burn the card: exact action still works
        self.consume(card)

    def test_added_or_removed_argument_invalidates(self):
        card = self.approved_card()
        with self.assertRaises(FingerprintMismatch):
            self.mgr.consume(USER, card.approval_id, "send_email",
                             "boss@example.com",
                             {"subject": "تقرير", "count": 1, "cc": "x@y.z"})
        with self.assertRaises(FingerprintMismatch):
            self.mgr.consume(USER, card.approval_id, "send_email",
                             "boss@example.com", {"subject": "تقرير"})

    def test_target_and_action_change_invalidate(self):
        card = self.approved_card()
        with self.assertRaises(FingerprintMismatch):
            self.consume(card, target="other@example.com")
        with self.assertRaises(FingerprintMismatch):
            self.consume(card, action="send_sms")

    def test_argument_type_change_invalidates(self):
        # 1 vs "1" vs True vs 1.0 must all differ
        prints = {action_fingerprint(USER, "a", "t", {"v": v})
                  for v in (1, "1", True, 1.0)}
        self.assertEqual(len(prints), 4)
        card = self.approved_card()
        with self.assertRaises(FingerprintMismatch):
            self.consume(card, arguments={"count": "1"})

    def test_nested_argument_change_invalidates(self):
        card = self.approved_card(
            arguments={"recipients": ["a@x", "b@x"], "opts": {"urgent": False}})
        with self.assertRaises(FingerprintMismatch):
            self.mgr.consume(USER, card.approval_id, "send_email",
                             "boss@example.com",
                             {"recipients": ["a@x", "evil@x"],
                              "opts": {"urgent": False}})
        with self.assertRaises(FingerprintMismatch):
            self.mgr.consume(USER, card.approval_id, "send_email",
                             "boss@example.com",
                             {"recipients": ["a@x", "b@x"],
                              "opts": {"urgent": True}})

    def test_argument_order_does_not_matter(self):
        card = self.approved_card()
        receipt = self.mgr.consume(USER, card.approval_id, "send_email",
                                   "boss@example.com",
                                   {"count": 1, "subject": "تقرير"})
        self.assertEqual(receipt.fingerprint, card.fingerprint)

    def test_fingerprint_includes_user(self):
        self.assertNotEqual(
            action_fingerprint(USER, "a", "t", {}),
            action_fingerprint(OTHER, "a", "t", {}))

    def test_unfingerprintable_arguments_rejected(self):
        for bad in ({"v": object()}, {"v": float("nan")},
                    {"v": float("inf")}, {1: "x"}):
            with self.assertRaises(ValidationError):
                make_action(arguments=bad)

    def test_canonical_encode_distinguishes_containers(self):
        self.assertNotEqual(canonical_encode([1, 2]),
                            canonical_encode((1, 2)))
        self.assertEqual(canonical_encode({2, 1}), canonical_encode({1, 2}))
        aware = datetime(2027, 1, 1, tzinfo=timezone.utc)
        self.assertEqual(canonical_encode({"at": aware}),
                         canonical_encode({"at": aware}))


class TestExpiry(ApprovalTestCase):
    def test_pending_card_expires_and_cannot_be_approved(self):
        card = self.request(ttl_seconds=60)
        self.clock.advance(61)
        self.assertEqual(self.mgr.get_card(USER, card.approval_id).status,
                         ApprovalStatus.EXPIRED)
        with self.assertRaises(ApprovalExpired):
            self.mgr.approve(USER, card.approval_id)

    def test_approved_card_expires_before_use(self):
        card = self.approved_card(ttl_seconds=60)
        self.clock.advance(60)  # exactly at the deadline counts as expired
        with self.assertRaises(ApprovalExpired):
            self.consume(card)

    def test_card_usable_just_before_deadline(self):
        card = self.approved_card(ttl_seconds=60)
        self.clock.advance(59)
        self.consume(card)

    def test_expire_sweep_reports_ids_once(self):
        a = self.request(ttl_seconds=10)
        b = self.request(ttl_seconds=10_000)
        self.clock.advance(11)
        self.assertEqual(self.mgr.expire_sweep(), [a.approval_id])
        self.assertEqual(self.mgr.expire_sweep(), [])
        self.assertEqual(self.mgr.get_card(USER, b.approval_id).status,
                         ApprovalStatus.PENDING)

    def test_invalid_ttl_rejected(self):
        for ttl in (0, -5, 8 * 24 * 3600, float("nan")):
            with self.assertRaises(ValidationError):
                self.request(ttl_seconds=ttl)


class TestUserIsolation(ApprovalTestCase):
    def test_other_user_cannot_see_decide_or_consume(self):
        card = self.request()
        with self.assertRaises(ApprovalNotFound):
            self.mgr.get_card(OTHER, card.approval_id)
        with self.assertRaises(ApprovalNotFound):
            self.mgr.approve(OTHER, card.approval_id)
        with self.assertRaises(ApprovalNotFound):
            self.mgr.deny(OTHER, card.approval_id)
        self.mgr.approve(USER, card.approval_id)
        with self.assertRaises(ApprovalNotFound):
            self.consume(card, user_id=OTHER)
        self.consume(card)  # owner's approval untouched by the attempts

    def test_lists_and_stats_are_per_user(self):
        self.request()
        self.mgr.request_approval(make_action(user_id=OTHER))
        self.assertEqual(len(self.mgr.list_pending(USER)), 1)
        self.assertEqual(len(self.mgr.list_pending(OTHER)), 1)
        self.assertEqual(self.mgr.stats(USER)["cards"]["pending"], 1)
        self.assertEqual(self.mgr.stats(OTHER)["cards"]["pending"], 1)

    def test_unknown_id_is_not_found(self):
        with self.assertRaises(ApprovalNotFound):
            self.mgr.get_card(USER, "apr_doesnotexist")


class TestAllowRules(ApprovalTestCase):
    def make_rule(self, **overrides):
        fields = dict(user_id=USER, action="send_email",
                      target="boss@example.com",
                      arguments={"subject": "تقرير", "count": 1})
        fields.update(overrides)
        return self.mgr.create_allow_rule(**fields)

    def test_matching_rule_auto_approves_but_still_one_time(self):
        rule = self.make_rule()
        card = self.request()
        self.assertEqual(card.status, ApprovalStatus.APPROVED)
        self.assertEqual(card.auto_rule_id, rule.rule_id)
        self.consume(card)
        with self.assertRaises(AlreadyConsumed):
            self.consume(card)

    def test_rule_does_not_match_changed_arguments(self):
        self.make_rule()
        card = self.request(arguments={"subject": "تقرير", "count": 5})
        self.assertEqual(card.status, ApprovalStatus.PENDING)
        card2 = self.request(target="other@example.com")
        self.assertEqual(card2.status, ApprovalStatus.PENDING)

    def test_rule_is_per_user(self):
        self.make_rule()
        card = self.mgr.request_approval(make_action(user_id=OTHER))
        self.assertEqual(card.status, ApprovalStatus.PENDING)

    def test_revoked_rule_stops_auto_approving(self):
        rule = self.make_rule()
        self.mgr.revoke_rule(USER, rule.rule_id)
        self.assertEqual(self.request().status, ApprovalStatus.PENDING)
        with self.assertRaises(InvalidState):
            self.mgr.revoke_rule(USER, rule.rule_id)
        self.assertEqual(self.mgr.list_rules(USER), [])
        self.assertEqual(len(self.mgr.list_rules(USER, include_inactive=True)), 1)

    def test_other_user_cannot_revoke_rule(self):
        rule = self.make_rule()
        with self.assertRaises(RuleNotFound):
            self.mgr.revoke_rule(OTHER, rule.rule_id)
        with self.assertRaises(RuleNotFound):
            self.mgr.get_rule(OTHER, rule.rule_id)

    def test_max_uses_exhausts_rule(self):
        self.make_rule(max_uses=2)
        self.assertEqual(self.request().status, ApprovalStatus.APPROVED)
        self.assertEqual(self.request().status, ApprovalStatus.APPROVED)
        self.assertEqual(self.request().status, ApprovalStatus.PENDING)

    def test_rule_ttl_expires(self):
        self.make_rule(ttl_seconds=60)
        self.clock.advance(61)
        self.assertEqual(self.request().status, ApprovalStatus.PENDING)

    def test_risk_ceiling_and_critical_never_auto(self):
        self.make_rule(max_risk=RiskLevel.LOW)
        self.assertEqual(self.request().status, ApprovalStatus.PENDING)
        self.mgr.create_allow_rule(
            USER, "wipe_disk", "/dev/sda", arguments={},
            max_risk=RiskLevel.HIGH)
        card = self.mgr.request_approval(make_action(
            action="wipe_disk", target="/dev/sda", arguments={},
            risk=RiskLevel.CRITICAL))
        self.assertEqual(card.status, ApprovalStatus.PENDING)

    def test_broad_or_wildcard_rules_rejected(self):
        for action, target in (("send_*", "boss@example.com"),
                               ("send_email", "*"),
                               ("send_email", "/"),
                               ("*", "*")):
            with self.assertRaises(ValidationError):
                self.mgr.create_allow_rule(USER, action, target)
        with self.assertRaises(ValidationError):
            self.make_rule(max_risk=RiskLevel.CRITICAL)
        with self.assertRaises(ValidationError):
            self.make_rule(max_uses=0)

    def test_duplicate_active_rule_rejected_but_allowed_after_revoke(self):
        rule = self.make_rule()
        with self.assertRaises(ValidationError):
            self.make_rule()
        self.mgr.revoke_rule(USER, rule.rule_id)
        self.make_rule()  # fine now


class TestAuditChain(ApprovalTestCase):
    def test_full_lifecycle_is_logged_and_chain_verifies(self):
        card = self.approved_card()
        with self.assertRaises(FingerprintMismatch):
            self.consume(card, arguments={"count": 9})
        self.consume(card)
        events = [e.event for e in self.mgr.audit_log(USER)]
        self.assertEqual(events, ["requested", "approved",
                                  "consume_rejected", "consumed"])
        self.assertTrue(self.mgr.verify_audit_chain())
        self.assertEqual(self.mgr.audit_head(),
                         self.mgr.audit_log()[-1].entry_hash)

    def test_audit_log_filtered_per_user(self):
        self.request()
        self.mgr.request_approval(make_action(user_id=OTHER))
        self.assertEqual(len(self.mgr.audit_log(USER)), 1)
        self.assertEqual(len(self.mgr.audit_log()), 2)
        self.assertTrue(self.mgr.verify_audit_chain())

    def test_tampered_snapshot_fails_restore(self):
        card = self.approved_card()
        self.consume(card)
        snapshot = self.mgr.to_dict()
        restored = ApprovalManager.from_dict(copy.deepcopy(snapshot),
                                             clock=self.clock)
        self.assertTrue(restored.verify_audit_chain())
        tampered = copy.deepcopy(snapshot)
        tampered["audit"][0]["details"]["target"] = "evil@example.com"
        with self.assertRaises(ValidationError):
            ApprovalManager.from_dict(tampered, clock=self.clock)
        truncated = copy.deepcopy(snapshot)
        truncated["audit"] = truncated["audit"][:-1]
        with self.assertRaises(ValidationError):  # head mismatch
            ApprovalManager.from_dict(truncated, clock=self.clock)

    def test_audit_does_not_store_raw_arguments(self):
        card = self.approved_card(
            arguments={"subject": "سرّي جدًا", "count": 1})
        self.mgr.consume(USER, card.approval_id, "send_email",
                         "boss@example.com",
                         {"subject": "سرّي جدًا", "count": 1})
        blob = str([e.to_dict() for e in self.mgr.audit_log()])
        self.assertNotIn("سرّي جدًا", blob)


class TestPersistenceAndValidation(ApprovalTestCase):
    def test_snapshot_round_trip_preserves_state(self):
        rule = self.mgr.create_allow_rule(
            USER, "read_file", "/etc/hosts", arguments={})
        pending = self.request()
        consumed = self.approved_card(target="a@b.c")
        self.mgr.consume(USER, consumed.approval_id, "send_email", "a@b.c",
                         {"subject": "تقرير", "count": 1})
        restored = ApprovalManager.from_dict(self.mgr.to_dict(),
                                             clock=self.clock)
        self.assertEqual(restored.get_card(USER, pending.approval_id).status,
                         ApprovalStatus.PENDING)
        with self.assertRaises(AlreadyConsumed):
            restored.consume(USER, consumed.approval_id, "send_email",
                             "a@b.c", {"subject": "تقرير", "count": 1})
        self.assertEqual(restored.get_rule(USER, rule.rule_id).rule_id,
                         rule.rule_id)
        restored.approve(USER, pending.approval_id)  # still functional
        self.assertTrue(restored.verify_audit_chain())

    def test_tampered_card_fingerprint_fails_restore(self):
        self.request()
        snapshot = self.mgr.to_dict()
        snapshot["cards"][0]["arguments"]["count"] = 999
        with self.assertRaises(ValidationError):
            ApprovalManager.from_dict(snapshot, clock=self.clock)

    def test_invalid_action_fields_rejected(self):
        for overrides in ({"user_id": ""}, {"action": " "}, {"target": ""},
                          {"effect": ""}, {"will_not_happen": ()},
                          {"will_not_happen": ("x", "x")},
                          {"risk": "extreme"}):
            with self.assertRaises(ValidationError):
                make_action(**overrides)

    def test_purge_terminal_keeps_audit(self):
        card = self.approved_card()
        self.consume(card)
        self.request(ttl_seconds=10_000)
        self.clock.advance(3600)
        self.assertEqual(self.mgr.purge_terminal(USER,
                                                 older_than_seconds=60), 1)
        self.assertEqual(len(self.mgr.list_cards(USER)), 1)
        self.assertTrue(self.mgr.verify_audit_chain())
        self.assertEqual(self.mgr.audit_log(USER)[-1].event, "purged")

    def test_concurrent_consume_succeeds_exactly_once(self):
        card = self.approved_card()
        outcomes = []

        def attempt():
            try:
                self.consume(card)
                outcomes.append("ok")
            except AlreadyConsumed:
                outcomes.append("rejected")

        threads = [threading.Thread(target=attempt) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(outcomes.count("ok"), 1)
        self.assertEqual(outcomes.count("rejected"), 15)
        self.assertTrue(self.mgr.verify_audit_chain())


if __name__ == "__main__":
    unittest.main()
