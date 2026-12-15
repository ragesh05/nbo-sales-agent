import json
from datetime import date
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock

from nbo.agent import AccountState, Ranking, RecommendationError, generate, guard


def response(content):
    result = MagicMock()
    result.choices[0].message.content = content
    return result


class RankingTests(IsolatedAsyncioTestCase):
    async def test_partial_ranking_after_invalid_json(self):
        offer = dict(product="CRM", plan="Business", offer="Upgrade", score=90,
                     reasons=["Routing"], citations=["S1", "unknown"])
        items = [{}, dict(offer, score="high"), dict(offer, citations=["unknown"]), offer]
        client = MagicMock()
        create = client.chat.completions.create = AsyncMock(side_effect=[
            response("{"), response(json.dumps(dict(answer="", offers=items)))
        ])
        ranking = await generate(client, "", Ranking)
        self.assertEqual(create.await_count, 2)
        state = AccountState(**{field: [] for field in AccountState.model_fields})
        offers, log = guard(state, ranking.offers, date.today(), {"S1": "catalog"})
        self.assertEqual(offers, [dict(offer, citations=["S1"])])
        self.assertEqual(len(log), 1)

    async def test_invalid_json_retry_limit(self):
        client = MagicMock()
        create = client.chat.completions.create = AsyncMock(return_value=response("{"))
        with self.assertRaises(RecommendationError):
            await generate(client, "", Ranking)
        self.assertEqual(create.await_count, 2)
