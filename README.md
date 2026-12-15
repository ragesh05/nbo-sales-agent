# Next Best Experience - Banking

Harbor & Pine Bank is fictional. Select a customer and ask “What is the next best experience?” to see a ranked action, channel, contact window and supporting memory.

| Customer | Expected priority |
| --- | --- |
| Maya Ortiz | Sell savings through mobile app push this week |
| Daniel Okafor | Serve today by phone and resolve the duplicate charge before any sale |
| Priya Raman | Retain or educate through secure email with optional branch support |

## Run locally

Use the configured virtual environment and Cognee and OpenAI credentials. Stop the server with `fuser -k 8080/tcp` before loading local memory.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python memory_app.py load
./run.sh
```

Open http://localhost:8080. Loading replaces legacy sales profiles and datasets once and skips populated banking datasets on repeat runs. Checkpoints remain in build_history. Ask “How were you built?” for the original checkpoint.

FastAPI retrieves Cognee CHUNKS on each chat turn. The agent parses customer state from scoped records, asks the model to rank experiences using the playbook and applies Python guards before rendering cards. Scores express priority. The demo uses the December 15, 2026 snapshot and customer-local contact windows. It does not contact customers or execute transactions.

POST /api/chat takes account, message and optional history. POST /api/feedback takes account, title, type, outcome (accepted or rejected) and reason. POST /api/followup takes account, text and an ISO due date. Both writes use Cognee remember and improve. GET /api/followups?account=... recalls scheduled tasks.

Run tests with `.venv/bin/python -m unittest discover -s tests`.
