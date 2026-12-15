# Next Best Experience - Banking

Harbor & Pine Bank is fictional. Choose a demo profile and ask a question in your own words. Expand “Why this? · memory used” to see recalled records and blocked actions. The dropdown simulates login.

| Customer | Expected priority |
| --- | --- |
| Maya Ortiz | Sell savings through mobile app push this week |
| Daniel Okafor | Serve today by phone and resolve the duplicate charge before any sale |
| Priya Raman | Retain or educate in private app chat |

## Run locally

Use the configured virtual environment and Cognee and OpenAI credentials. Stop the server with `fuser -k 8080/tcp` before loading local memory.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python memory_app.py load
./run.sh
```

Open http://localhost:8080. Loading replaces legacy sales profiles and datasets once and skips populated banking datasets on repeat runs. Checkpoints remain in build_history. Ask “How were you built?” for the original checkpoint.

FastAPI retrieves Cognee CHUNKS on each chat turn. The model extracts component-tagged signals and answers the question. Python selects at most one action from the recalled playbook. The December 15, 2026 demo records preferences and call-back requests without contacting customers or executing transactions.

POST /api/chat takes account, message and optional history. POST /api/feedback takes account, title, type, outcome (accepted or rejected) and reason. POST /api/followup takes account, text and an ISO due date. Both writes use Cognee remember and improve. GET /api/followups?account=... recalls scheduled tasks.

Run tests with `.venv/bin/python -m unittest discover -s tests`.

## Design decision: component-ordered NBX guard

We tried sales-style single-offer ranking. We learned that billing fixes and customer care must come first in banking. Financial stress and consent must outrank sales, and customers need to see which records shaped a recommendation.

We changed the Python guard to check billing disputes and care complaints first, then spending stress, marketing permissions, ownership and recent rejections. Only then can spending signals support a sale. CX supplies sentiment and contact preferences. Each card includes component tags and citations to the recalled snippets.

Marketing records use an explicit channel allowlist. Opt-outs override it. A rejection blocks the same playbook title for 90 days unless marketing documents a later change in the form `Change: Product title | YYYY-MM-DD | reason`.
