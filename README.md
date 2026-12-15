# Next Best Experience - Banking (Harbor & Pine Bank)

Live demo: https://nstzr-2a09-bac5-80cb-1678--23d-bb.free.pinggy.net (temporary free tunnel to the presenter's machine; it may rotate, so for a stable demo run it locally with the steps below)

Repo: https://entire.com/et/nbo-agent/nbo-sales-agent

**Problem** — Customers repeat requests across conversations and receive promotions while service problems remain unresolved. Harbor & Pine Bank remembers what customers asked for and brings it up when the bank can help.

**Track — Company Brain.** Customers and bankers draw on the same institutional memory across billing, service, marketing and product teams.

**Data sources and Cognee datasets** — All bank records are synthetic.

| Source | Datasets |
| --- | --- |
| Profiles, chat and complaint logs, account and transaction notes | `customers`, `chat_complaint_logs`, `account_transaction_notes` |
| Five banking components and the NBX playbook | `billing`, `marketing`, `cx`, `care`, `spending`, `playbook` |
| Customer requests, campaign launches, decisions and scheduled calls | `customer_requests`, `campaigns`, `feedback`, `followups` |
| Entire checkpoint excerpts | `build_history` |

**Runtime memory** — FastAPI asks Cognee for relevant chunks on each turn. The model extracts signals and matches remembered requests to campaigns. A Python guard prioritizes billing and care fixes, checks financial stress and marketing consent, then considers ownership and recent rejections before recommending an offer. Component tags connect each recommendation to its evidence.

**Entire** tracked Codex sessions and checkpoints were pushed to `et/nbo-agent/nbo-sales-agent`. The highlight is **01M9XT2Z1D8BDNCPW4RXPF127N**, which introduced the ordered banking guard, component attribution and customer-facing chat. Earlier checkpoint **01M9XRMH00P971KVYANQTH3V32** records the original ranking decision.

**Bonus features**

- Feedback uses Cognee remember and improve so later recommendations reflect customer decisions.
- The **Why this?** panel exposes recalled evidence and blocked actions.
- The agent remembers unmet requests, schedules call-back follow-ups and drafts messages. It never sends messages or executes transactions.
- The app explains its development from checkpoint memory.
- Banker view and customer chat share one memory.

## Three-minute customer demo

Start with a reset in **Bank console**. The profile selector simulates login.

Emily Carter is a salaried Voyager Travel Card holder. Jessica Miller is a young professional. Mike Johnson runs Johnson's Coffee Roasters, an SME merchant. Robert Thompson is retired.

1. **0:00–1:10 · Emily Carter** — “Can you waive the annual fee on my travel card?” No annual waiver is available yet. Open **Why this?** to see the remembered request. The overseas decline needs attention first and its fee is separate. In **Bank console**, choose **Simulate +1 month & launch campaign**. Restart the server or simply click **New chat** as Emily. Before typing, look for good news about the annual waiver alongside decline support. Inspect the request and campaign evidence, then click **Accept**.
2. **1:10–1:35 · Jessica Miller** — “My salary arrives after my bill is due. Can you help with the late fee?” Look for a waiver and a move to the 25th. Check why car-loan promotions are blocked.
3. **1:35–2:00 · Mike Johnson** — “My shop’s settlements keep arriving late. What can you do?” Look for next-day settlement through the relationship manager.
4. **2:00–2:20 · Robert Thompson** — “My deposit matures soon. Can someone call me about a low-risk option?” Look for one banker call and a deposit renewal ladder.
5. **2:20–3:00 · Behind the scenes** — Ask “How were you built?” and find the banking checkpoint above. Switch to **Banker view** and ask about the deposit again. Compare the draft phone script with the customer advice and inspect the shared evidence.

## Run locally

Use the configured virtual environment and Cognee and OpenAI credentials. If the server is already running, stop it with `fuser -k 8080/tcp` before loading local memory.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python memory_app.py load
.venv/bin/python -m unittest discover -s tests
./run.sh
```

**Success check** — Open http://localhost:8080 and confirm all four profiles appear. In another terminal run the following checks.

```sh
curl -fsS http://localhost:8080/api/health
curl -fsS http://localhost:8080/api/chat -H 'Content-Type: application/json' \
  -d '{"account":"Emily Carter","message":"How were you built?"}'
```

Expect `{"status":"ok"}` and a chat answer citing `01M9XT2Z1D8BDNCPW4RXPF127N` from `build_history`. After Emily accepts, a fresh chat should skip the same campaign. Reset in **Bank console** to clear requests, campaigns, feedback, follow-ups and the simulated date while keeping build history.
