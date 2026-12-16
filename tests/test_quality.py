import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from httpx import ASGITransport, AsyncClient

import app
from nbo import agent, memory


class QualityTests(IsolatedAsyncioTestCase):
    def test_lost_card(self):
        rule = (memory.DATA / memory.FILES["playbook"]).read_text()
        answer = agent.direct_reply("I lost my card", [
            dict(dataset="playbook", text=rule),
            dict(dataset="care", text="Need: Overseas decline")])
        for word in ("freeze", "replacement", "confirm"):
            self.assertIn(word, answer)
        self.assertNotIn("unblock", answer)

    def test_nonsense(self):
        self.assertIn("didn’t understand", agent.direct_reply("asdkjh qwe 123 ???", []))

    def test_card_not_repeated(self):
        card = [dict(title="Overseas decline")]
        history = [dict(role="assistant", card=card[0]["title"])]
        self.assertEqual(agent.visible_cards(card, [], history, "thanks"), [])
        self.assertEqual(agent.visible_cards(card, [], history, "help"), card)
        for outcome in ("accepted", "rejected"):
            event = SimpleNamespace(reported=True, title=card[0]["title"], outcome=outcome)
            self.assertEqual(agent.visible_cards(card, [event], history, "help"), [])

    async def test_unknown_customer(self):
        with patch.object(app, "accounts", AsyncMock(return_value=["Emily Carter"])), \
             patch.object(agent, "recommend", AsyncMock()) as recommend:
            async with AsyncClient(transport=ASGITransport(app=app.app), base_url="http://test") as client:
                response = await client.post("/api/chat", json=dict(account="Nobody", message="hi"))
            self.assertEqual(response.status_code, 404)
            recommend.assert_not_called()

    async def test_concurrent_recall(self):
        names = {"playbook", "feedback", "customer_requests", "campaigns", "followups"}
        started = set()
        ready = asyncio.Event()

        async def recall(query, datasets, **kwargs):
            started.update(datasets)
            if started == names:
                ready.set()
            await asyncio.wait_for(ready.wait(), 1)
            return []

        available = [SimpleNamespace(name=n) for n in names]
        with patch.object(memory.cognee.datasets, "list_datasets", AsyncMock(return_value=available)), \
             patch.object(memory.cognee, "recall", recall):
            await memory.recall_context("Emily Carter", "hi")
        self.assertEqual(started, names)

    async def test_parallel_banker_requests_retry_transient_failure(self):
        failed = False

        async def recall(query, datasets, **kwargs):
            nonlocal failed
            if not failed:
                failed = True
                raise RuntimeError("busy")
            await asyncio.sleep(0)
            return [SimpleNamespace(text=(memory.DATA / memory.FILES[datasets[0]]).read_text())]

        available = [SimpleNamespace(name=n) for n in memory.FILES]
        with patch.object(memory, "_profiles", {}), \
             patch.object(memory.cognee.datasets, "list_datasets", AsyncMock(return_value=available)), \
             patch.object(memory.cognee, "recall", recall):
            results = await asyncio.gather(*(
                agent.recommend(name, "What should we do today?", [], banker=True)
                for name in ("Jessica Miller", "Emily Carter")))
        for result, title in zip(results, ("Payday alignment", "Overseas decline")):
            card, = result["experiences"]
            self.assertEqual(card["title"], title)
            self.assertIn(card["staff_actions"], result["answer"])
            self.assertNotIn("Pause", card["customer_message"])

    async def test_decline_report_vs_unavailable_fee_request(self):
        account = "Emily Carter"
        hits = [dict(dataset=k, text=memory._account_excerpt(k, (memory.DATA / path).read_text(), account))
                for k, path in memory.FILES.items()]
        with patch.object(memory, "recall_context", AsyncMock(return_value=hits)), \
             patch.object(memory, "_record", AsyncMock()) as record:
            report = await agent.recommend(account, "My card was declined abroad", [])
            record.assert_awaited_once()
            self.assertEqual(record.await_args.args[:2], ("feedback", account))
            self.assertIn("resolved inline", record.await_args.args[2])
            record.reset_mock()
            card, = report["experiences"]
            self.assertEqual(card["title"], "No-FX-fee travel card")
            for word in ("unblock", "refund"):
                self.assertLess(report["answer"].index(word), report["answer"].index("By the way"))
            request = await agent.recommend(account, "Can you waive the annual fee on my travel card?", [])
            record.assert_awaited_once()
            self.assertEqual(record.await_args.args[:2], ("customer_requests", account))
            self.assertIn("annual fee", record.await_args.args[2].lower())
            self.assertIn("saved", request["answer"])
            self.assertFalse(request["experiences"])
