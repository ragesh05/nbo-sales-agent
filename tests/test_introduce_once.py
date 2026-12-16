import unittest
from unittest.mock import AsyncMock, patch
from nbo import agent


class IntroduceOnce(unittest.IsolatedAsyncioTestCase):
    async def test_offer_introduced_once_then_new_offer_allowed(self):
        agent.clear_conversations()
        card = lambda t: dict(answer="x", experiences=[dict(title=t)], memory=[], guard_log=[])
        with patch.object(agent, "current_offer", AsyncMock(return_value=card("Payday alignment"))):
            first = await agent.introduce_offer("Jessica Miller", "You're welcome!")
            second = await agent.introduce_offer("Jessica Miller", "You're welcome!")
        self.assertEqual(first["experiences"][0]["title"], "Payday alignment")
        self.assertEqual(second["experiences"], [])
        self.assertEqual(second["answer"], "You're welcome!")
        with patch.object(agent, "current_offer", AsyncMock(return_value=card("Annual fee waiver"))):
            new = await agent.introduce_offer("Jessica Miller", "Hi!")
        self.assertEqual(new["experiences"][0]["title"], "Annual fee waiver")
        await agent.greeting("Jessica Miller")
        with patch.object(agent, "current_offer", AsyncMock(return_value=card("Payday alignment"))):
            again = await agent.introduce_offer("Jessica Miller", "Hi!")
        self.assertEqual(again["experiences"][0]["title"], "Payday alignment")
