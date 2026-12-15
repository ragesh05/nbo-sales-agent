import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import app
from nbo import agent, memory


class Latency(IsolatedAsyncioTestCase):
    def setUp(self):
        chunks = {k: [(memory.DATA / v).read_text()] for k, v in memory.FILES.items()}
        chunks.update({k: [] for k in memory.DYNAMIC})
        self.chunks = chunks
        self.enterContext(patch.object(memory, "_snapshot", chunks))
        self.enterContext(patch.object(memory, "OUTBOX", Path(self.enterContext(TemporaryDirectory()))))
        self.enterContext(patch.object(memory, "save", AsyncMock()))
        self.enterContext(patch.object(app, "accounts", AsyncMock(return_value=["Emily Carter", "Mike Johnson"])))

    async def asyncTearDown(self):
        await memory.drain()

    def test_history_without_card_is_accepted(self):
        body = app.Chat(account="Emily Carter", message="Any offers for me?", history=[
            {"role": "assistant", "content": "Hi!", "card": ""}, {"role": "user", "content": "Hi"}])
        self.assertEqual(body.history, [{"role": "assistant", "content": "Hi!"}, {"role": "user", "content": "Hi"}])

    async def test_missing_profile_uses_source_file(self):
        self.chunks["billing"] = []
        self.chunks["care"] = ["Source: care.md\n## Someone Else\nOPEN nothing"]
        hits = await memory.recall_context("Emily Carter", "Hi")
        self.assertTrue(set(memory.FILES).issubset(h["dataset"] for h in hits))
        d = await agent.recommend("Emily Carter", "Hi", [])
        self.assertNotIn("couldn’t retrieve", d["answer"])

    async def test_slow_reply_falls_back_inside_budget(self):
        async def slow(*args, **kwargs):
            await asyncio.sleep(30)
        loop = asyncio.get_running_loop()
        with patch.object(agent, "recommend", slow), patch.object(app, "REPLY_BUDGET", .2):
            start = loop.time()
            for banker in (False, True):
                out = await app.chat(app.Chat(account="Mike Johnson", message="Tell me about my account", banker=banker))
                self.assertTrue(out["experiences"])
                self.assertEqual(out["experiences"][0]["title"], "Settlement support")
            self.assertLess(loop.time() - start, 2)

    async def test_model_failure_falls_back(self):
        with patch.object(agent, "recommend", AsyncMock(side_effect=agent.RecommendationError("x"))):
            out = await app.chat(app.Chat(account="Emily Carter", message="Tell me about my account"))
        self.assertTrue(out["answer"])
