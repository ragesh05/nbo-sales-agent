# Next Best Experience - Banking (Harbor & Pine Bank)

Live demo: hosted on Novita - link added at submission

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

Use the profile selector to switch customers. Each greeting shows an offer. Ask “Any offers?” to see it again, then open **Why this?** to inspect the Cognee records behind it.

1. **Emily Carter · 0:00–1:15** — Before launch, ask “Can you waive the annual fee on my travel card?” The bank remembers the request. In **Bank console**, choose **Simulate +1 month & launch campaign**. Click **New chat** as Emily. Before you type, the bank offers to waive her $95 Voyager annual fee for one year. Open **Why this?** to see last month’s request and the live campaign. Accept, then ask “Any offers?” to see the no-FX-fee card tied to rising travel spending.
2. **Jessica Miller · 1:15–1:50** — Ask “Why was I charged a late fee?” Her salary moved from the 1st to the 25th. **Payday alignment** moves the due date to the 25th and waives the late fee. Accept and ask “Any offers?” for a savings plan.
3. **Mike Johnson · 1:50–2:25** — Johnson’s Coffee Roasters has reported two settlement delays. Mike’s relationship manager can discuss next-day settlement and a small working-capital loan. Check the cash-flow evidence in **Why this?**
4. **Robert Thompson · 2:25–3:00** — Robert prefers low risk and a single phone call. Accept **Deposit renewal** to schedule one banker call a week before maturity to review the renewal rate for a fixed deposit ladder.

The service-first guard resolves Emily’s overseas decline and refunds its separate fee in one line before showing an offer.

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
