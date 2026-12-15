from datetime import date, timedelta
from unittest import TestCase

from nbo.agent import Assessment, decisions, guard
from nbo.memory import _account_excerpt, DATA, FILES


class BankingTests(TestCase):
    today = date(2026, 12, 15)

    def evaluate(self, customer="Maya Ortiz", **changes):
        snippets = []
        for dataset, path in FILES.items():
            text = _account_excerpt(dataset, (DATA / path).read_text(), customer)
            snippets.append(dict(id=dataset, dataset=dataset, text=text))
        snippets.extend(dict(id=k, dataset=k, text=v) for k, v in changes.items())
        state = Assessment(answer="", signals=[],
                           open_issue=False, financial_stress=False,
                           eligible_titles=[])
        return guard(state, snippets, list(decisions(snippets)), self.today)[0]

    def test_service_overrides_stress_and_sales(self):
        cards = self.evaluate("Daniel Okafor", spending="Stress: overdrafts")
        self.assertEqual([c["type"] for c in cards], ["serve"])
        self.assertIn("billing", cards[0]["components"])
        self.assertIn("care", cards[0]["citations"])

    def test_independent_service_triggers(self):
        for key in ("billing", "care"):
            self.assertEqual(self.evaluate(**{key: "OPEN dispute"})[0]["type"], "serve")

    def test_stress(self):
        self.assertEqual(self.evaluate("Priya Raman")[0]["type"], "retain")

    def test_consent(self):
        self.assertEqual(self.evaluate()[0]["channel"], "App push")
        for directive in ("Consent: None", "Opt-out: App push", "Opt-out: All"):
            self.assertFalse(self.evaluate(marketing=directive))
        self.assertTrue(self.evaluate(marketing="Opt-out: Email"))

    def test_owned(self):
        self.assertEqual(self.evaluate(customers="Owned: High-yield savings")[0]["title"], "Education savings")

    def test_rejection_window(self):
        for days in (90, 91):
            when = self.today - timedelta(days=days)
            cards = self.evaluate(marketing=f"{when} rejected High-yield savings because of fees.")
            self.assertEqual(cards[0]["title"] == "High-yield savings", days > 90)

    def test_feedback(self):
        feedback = ("Account: Maya Ortiz\nOn 2026-12-10, the outcome for sell: "
                    "High-yield savings was rejected because of fees.")
        self.assertEqual(self.evaluate(feedback=feedback)[0]["title"], "Education savings")
        self.assertEqual(self.evaluate(feedback=feedback,
                        marketing="Change: High-yield savings | 2026-12-12 | fees removed")[0]["title"], "High-yield savings")

    def test_isolation(self):
        for dataset in FILES.keys() - {"playbook"}:
            self.assertNotIn("Bob", _account_excerpt(dataset, "## Ann\nNone\n## Bob\nOPEN", "Ann"))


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
