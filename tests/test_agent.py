from datetime import date, timedelta
from unittest import TestCase, IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from nbo.agent import Assessment, decisions, guard
from nbo.memory import _account_excerpt, DATA, FILES


class BankingTests(TestCase):
    today = date(2026, 12, 15)

    def evaluate(self, customer="Emily Carter", **changes):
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
        cards = self.evaluate("Emily Carter", spending="Stress: overdrafts")
        self.assertEqual([c["type"] for c in cards], ["serve"])
        self.assertIn("billing", cards[0]["components"])
        self.assertIn("care", cards[0]["citations"])

    def test_independent_service_triggers(self):
        for key in ("billing", "care"):
            self.assertEqual(self.evaluate(**{key: "OPEN dispute"})[0]["type"], "serve")

    def test_cast(self):
        for name, kind, title in [
            ("Mike Johnson", "retain", "Settlement support"),
            ("Jessica Miller", "serve", "Payday alignment"),
            ("Robert Thompson", "educate", "Deposit renewal"),
            ("Emily Carter", "serve", "Overseas decline"),
        ]:
            card, = self.evaluate(name)
            self.assertEqual((card["type"], card["title"]), (kind, title))

    def test_campaign_rules(self):
        from nbo.agent import campaign_allowed
        hits = [dict(dataset="marketing", text="Consent: In-app"),
                dict(dataset="care", text="OPEN issue")]
        self.assertTrue(campaign_allowed(hits, [], "Campaign X", True))
        self.assertFalse(campaign_allowed(hits, [], "Campaign X", False))
        for outcome in ("accepted", "rejected"):
            feedback = dict(dataset="feedback", text=f"Account: Emily Carter\nOn 2026-12-10, the outcome for serve: Campaign X was {outcome} because preference.")
            self.assertFalse(campaign_allowed(hits, decisions([feedback]), "Campaign X", True))
        hits.append(dict(dataset="marketing", text="Opt-out: Email"))
        self.assertFalse(campaign_allowed(hits, [], "Campaign X", True))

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


class SalesGuardTests(TestCase):
    def cards(self, restrictions="", owned="", days=91):
        from nbo.agent import Signal
        today = date(2026, 12, 15)
        when = today - timedelta(days=days)
        records = {
            "customers": "Owned: " + owned,
            "marketing": f"Consent: In-app\nSavings plan\n{when} rejected Savings plan because fees\n{restrictions}",
            "billing": "", "care": "", "spending": "Pay rise",
            "playbook": "sell | Savings plan | Save | In-app | Today | marketing,spending",
        }
        snippets = [dict(id=k, dataset=k, text=v) for k, v in records.items()]
        state = Assessment(answer="", signals=[Signal(component="spending", fact="Pay rise")],
                           open_issue=False, financial_stress=False, eligible_titles=["Savings plan"])
        return guard(state, snippets, list(decisions(snippets)), today)[0]

    def test_campaign_consent_and_ownership(self):
        self.assertTrue(self.cards("Opt-out: Email"))
        self.assertFalse(self.cards("Opt-out: In-app"))
        self.assertFalse(self.cards("Consent: None"))
        self.assertFalse(self.cards(owned="Savings plan"))

    def test_recent_rejection_until_material_change(self):
        self.assertFalse(self.cards(days=90))
        self.assertTrue(self.cards(days=91))
        self.assertTrue(self.cards("Change: Savings plan | 2026-12-12 | fees removed", days=90))




class GreetingTests(IsolatedAsyncioTestCase):
    async def test_request_is_the_search_query_and_feedback_suppresses_campaign(self):
        from nbo import agent
        self.enterContext(patch.object(agent.memory, "remember_feedback", AsyncMock()))
        account = "Emily Carter"
        question = "Can you waive my Voyager annual fee?"
        request = dict(dataset="customer_requests",
                       text=f"Account: {account}\nOn 2026-12-15, requested: {question}")
        hits = [dict(dataset=k, text=_account_excerpt(k, (DATA / path).read_text(), account))
                for k, path in FILES.items()]
        campaign = "Campaign TEST launched 2027-01-14: Fee relief"
        match = agent.Match(fulfilled=True, service=True, subject="You asked about waiving your fee")
        with patch.object(agent.memory, "recall_context", AsyncMock(side_effect=[[request], hits, [request], hits])), \
             patch.object(agent.memory, "campaigns", AsyncMock(return_value=[campaign])) as search, \
             patch.object(agent.memory, "today", return_value=date(2027, 1, 14)), \
             patch.object(agent, "model", MagicMock()), \
             patch.object(agent, "generate", AsyncMock(return_value=match)):
            result = await agent.current_offer(account)
            search.assert_awaited_once_with(question)
            self.assertLess(result["answer"].index("unblock"), result["answer"].index("Good news"))
            self.assertIn("last month", result["answer"])
            self.assertEqual(result["answer"].lower().count("you asked about"), 1)
            self.assertEqual(result["experiences"][0]["citations"], ["S1", "S2"])
            self.assertEqual([h["dataset"] for h in result["memory"][:2]], ["customer_requests", "campaigns"])
            hits.append(dict(dataset="feedback", text=f"Account: {account}\nOn 2027-01-14, the outcome for serve: Campaign TEST was accepted because yes."))
            self.assertEqual((await agent.current_offer(account))["experiences"][0]["title"], "No-FX-fee travel card")
