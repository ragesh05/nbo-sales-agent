from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import app
from nbo import agent, memory


class RoundTwo(IsolatedAsyncioTestCase):
    def setUp(self):
        chunks = {k: [(memory.DATA / v).read_text()] for k, v in memory.FILES.items()}
        chunks.update({k: [] for k in memory.DYNAMIC})
        self.enterContext(patch.object(memory, "_snapshot", chunks))
        self.enterContext(patch.object(memory, "OUTBOX", Path(self.enterContext(TemporaryDirectory()))))
        self.enterContext(patch.object(memory, "save", AsyncMock()))
        self.enterContext(patch.object(app, "accounts", AsyncMock(return_value=[
            "Jessica Miller", "Emily Carter", "Mike Johnson"])))

    async def asyncTearDown(self):
        await memory.drain()

    async def decide(self, account, card, outcome="accepted"):
        return await app.feedback(app.Feedback(account=account, title=card["title"], type=card["type"],
                                                outcome=outcome, reason="she didn't like that offer"))

    async def test_resolution_then_travel(self):
        name = "Emily Carter"
        d = await agent.recommend(name, "card declined", [])
        self.assertNotIn("Staff actions", str(d["guard_log"]))
        await self.decide(name, d["experiences"][0])
        later = await agent.recommend(name, "Any offers?", [])
        self.assertEqual(later["experiences"][0]["title"], "No-FX-fee travel card")
        self.assertNotIn("unresolved", str(later["guard_log"]))

    async def test_raise_and_resolution(self):
        name = "Jessica Miller"
        d = await agent.recommend(name, "I got a pay rise", [])
        self.assertEqual(d["experiences"][0]["title"], "Payday alignment")
        await self.decide(name, d["experiences"][0])
        self.assertEqual((await agent.greeting(name))["experiences"][0]["title"], "Savings plan")

    async def test_rejection_and_unrelated_input(self):
        name = "Jessica Miller"
        d = await agent.greeting(name)
        await self.decide(name, d["experiences"][0], "rejected")
        after = await agent.recommend(name, "Any offers?", [])
        self.assertFalse(after["experiences"])
        self.assertFalse(after["memory_notes"])
        self.assertNotIn("Payday alignment", after["answer"])
        self.assertFalse((await agent.recommend("Mike Johnson", "asdf qwe", []))["guard_log"])

    async def test_rejection_then_fee_and_raise(self):
        name = "Jessica Miller"
        card = (await agent.greeting(name))["experiences"][0]
        feedback = await self.decide(name, card, "rejected")
        self.assertEqual(feedback["message"], agent.ACKNOWLEDGEMENT)
        for _ in range(2):
            reply = await agent.recommend(name, "Why was I charged a late fee?", [])
            for term in ("1st", "25th", "miss", "due date"):
                self.assertIn(term, reply["answer"])
            self.assertNotIn(agent.ACKNOWLEDGEMENT, reply["answer"])
            self.assertFalse(reply["experiences"])
        reply = await agent.recommend(name, "I just got a pay rise!", [])
        for term in ("Congratulations", "late fee", "savings plan", "in chat"):
            self.assertIn(term, reply["answer"])
        self.assertFalse(reply["experiences"])
        self.assertIn("no email", str(reply["guard_log"]))
        later = await agent.recommend(name, "Any offers?", [])
        self.assertTrue(any(h["dataset"] == "spending" and "Confirmed pay rise." in h["text"]
                            for h in later["memory"]))

    async def test_nonsense_suggestions(self):
        for message in ("zxqv blorp", "asdkjh qwe 123 ???"):
            reply = await agent.recommend("Robert Thompson", message, [])
            self.assertFalse(reply["experiences"])
            for term in ("didn’t understand", "balance", "fee", "card problem"):
                self.assertIn(term, reply["answer"])

    async def test_settlement(self):
        for banker in (True, False):
            d = await agent.recommend("Mike Johnson", "Any offers?", [], banker)
            self.assertEqual("Staff actions" in str(d["guard_log"]), banker)
            for term in ("small working-capital loan", "faster next-day settlement", "relationship manager"):
                self.assertIn(term, d["experiences"][0]["action"])
                self.assertIn(term, d["experiences"][0]["customer_message"])

    async def test_campaign(self):
        with patch.object(memory, "CLOCK", memory.OUTBOX / "clock.json"):
            campaign = (await app.launch())["campaigns"][0]
            self.assertEqual(set(campaign), {"title", "summary", "eligibility"})
            name = "Emily Carter"
            await self.decide(name, dict(type="serve", title=campaign["title"]))
            d = await agent.recommend(name, "annual fee?", [])
            self.assertIn("next statement", d["answer"])
            self.assertIn("approved - applies on next statement", str(d["memory"]))

    async def test_queue_and_recall_failure(self):
        with patch.object(memory.cognee, "recall", AsyncMock(side_effect=RuntimeError)):
            self.assertEqual(await memory.recall("test"), [])
        memory.enqueue("feedback", "Account: Test")
        self.assertTrue(list(memory.OUTBOX.glob("*.json")))
        await memory.drain()
        self.assertFalse(list(memory.OUTBOX.glob("*.json")))

    async def test_warm_skips_empty_feedback_and_replays_outbox(self):
        from types import SimpleNamespace
        datasets = [SimpleNamespace(name="feedback", id=1)]
        (memory.OUTBOX / "pending.json").write_text('["feedback", "Account: Test"]')
        with patch.object(memory.cognee.datasets, "list_datasets", AsyncMock(return_value=datasets)), \
             patch.object(memory.cognee.datasets, "list_data", AsyncMock(return_value=[])), \
             patch.object(memory.cognee, "recall", AsyncMock()) as recall:
            await memory.warm()
            recall.assert_not_awaited()
            hits = await memory.recall_context("Test", "history", datasets=["feedback"])
            self.assertEqual(hits[0]["text"], "Account: Test")
            await memory.drain()
            memory.save.assert_awaited_once_with("feedback", "Account: Test")

    async def test_callback_visible_before_flush(self):
        name = "Robert Thompson"
        with patch.object(app, "accounts", AsyncMock(return_value=[name])):
            d = await agent.greeting(name)
            await self.decide(name, d["experiences"][0])
            self.assertEqual((await app.followups(name))[0]["text"], "Deposit renewal call-back")

    async def test_mortgage_review_uses_playbook(self):
        d = await agent.recommend("Jessica Miller", "Can I get a mortgage?", [])
        self.assertIn("requires a banker review", d["answer"])
        self.assertIn("late fee", d["answer"])
        self.assertFalse(d["experiences"])
