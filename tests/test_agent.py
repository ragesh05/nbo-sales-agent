from datetime import date, timedelta
from unittest import TestCase

from nbo.agent import Candidate, extract, guard
from nbo.memory import _account_excerpt


class BankingTests(TestCase):
    def setUp(self):
        self.today = date(2026, 12, 15)
        self.hits = [{"dataset": "channels", "text": "Push | weekdays 16:00–19:00. Marketing opted in."}]
        self.sale = Candidate(type="sell", title="Personal loan", action="Discuss options",
                              score=100, citations=["S1"], reasons=["Requested"],
                              channel="Phone", timing="Now")

    def evaluate(self, dataset, text):
        state = extract(self.hits + [dict(dataset=dataset, text=text)])
        service = self.sale.model_copy(update=dict(type="serve", title="Refund", score=70))
        return guard(state, [self.sale, service], self.today, {"S1": "tickets"})[0]

    def test_complaint_overrides_score(self):
        cards = self.evaluate("tickets", "OPEN | Duplicate charge")
        self.assertEqual([c["type"] for c in cards], ["serve"])
        self.assertEqual(cards[0]["channel"], "Push")
        self.assertIn("Today", cards[0]["timing"])

    def test_no_unsupported_hardship(self):
        self.sale = self.sale.model_copy(update=dict(type="retain", title="Hardship assistance"))
        cards = self.evaluate("tickets", "None")
        self.assertFalse(any(card["type"] == "retain" for card in cards))

    def test_stress(self):
        self.assertFalse(self.evaluate("transactions", "Missed card payment"))

    def test_rejection_window(self):
        for days in (90, 91):
            when = self.today - timedelta(days=days)
            cards = self.evaluate("offers", f"{when} rejected Personal loan because of debt.")
            self.assertEqual(cards[0]["type"] == "sell", days > 90)

    def test_feedback(self):
        cards = self.evaluate("feedback", "Account: Test\nOn 2026-12-10, the outcome for sell: "
                              "Personal loan was rejected because of debt.")
        self.assertEqual([c["type"] for c in cards], ["serve"])

    def test_isolation(self):
        self.assertNotIn("Bob", _account_excerpt("tickets", "## Ann\nNone\n## Bob\nOPEN", "Ann"))
        self.assertNotIn("Bob", _account_excerpt("accounts", "Ann,Loan\nBob,Card", "Ann"))


class LoadTests(TestCase):
    def test_populated_datasets_are_skipped(self):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch
        from nbo import memory

        existing = [SimpleNamespace(name=k, id=k) for k in memory.DATASETS]
        checkpoints = [{"text": p.name} for p in memory.DATA.glob("checkpoint_*.md")]
        with patch.object(memory.cognee.datasets, "list_datasets", AsyncMock(return_value=existing)), \
             patch.object(memory.cognee.datasets, "list_data", AsyncMock(return_value=["indexed"])), \
             patch.object(memory, "recall_build", AsyncMock(return_value=checkpoints)), \
             patch.object(memory.cognee, "remember", AsyncMock()) as remember:
            asyncio.run(memory.load_all())
            remember.assert_not_awaited()
