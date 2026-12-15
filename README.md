# NBO Sales Agent

A sales rep preparing for a call can ask what to offer next, see which purchases and conversations support the answer, and schedule a follow-up. The agent uses Cognee to carry account knowledge across sessions, including why a customer declined an offer, so the next rep can pick up where the last conversation ended.

## Track — Company Brain - Sales Memory

Sales knowledge is spread across transactions, call notes and individual reps. This project gives the team a shared account history that changes when a rep records an outcome or schedules work. A fresh chat can use those decisions without needing the previous conversation.

## Architecture and data sources

The browser in `static/index.html` talks to FastAPI in `app.py`. The agent in `nbo/agent.py` uses `nbo/memory.py` to read and write one Cognee dataset per domain. All Nimbus Cloud Suite accounts, purchases, conversations and products are fictional. The development excerpt comes from the actual project.

| Dataset | Source | What it supplies |
| --- | --- | --- |
| customers | data/customers.md | Profiles and current plans |
| purchases | data/purchases.csv | Transactions and seat counts |
| interactions | data/call_notes.md | Preferences, objections and timing |
| catalog | data/catalog_offer_rules.md | Product terms and eligibility |
| feedback | Rep decisions | Accepted or rejected offers and reasons |
| followups | Rep actions | Tasks and due dates |
| build_history | data/checkpoint_*.md | Design decisions and checkpoint citations |

### How memory works at runtime

Each chat turn calls Cognee recall with `SearchType.CHUNKS`. For sales questions, the agent filters account records to the selected customer and includes shared catalog rules. It assigns snippet IDs so reps can inspect the evidence.

1. **Extract account state.** The model turns snippets into structured ownership, feedback events, objections and preferences.
2. **Rank and guard.** The model proposes candidates using that state and the catalog. Python removes owned product-plan pairs, unresolved rejections from the last 90 days and offers without a valid citation. It checks the CRM prerequisite for Analytics and boosts accepted products. Up to three offers survive. The guard depends on what extraction captured.

Development questions read only `build_history` and return the saved explanation with its checkpoint ID and no offers. They work without a customer.

## Bonus features

- **Memory that learns.** A rep records acceptance or rejection with a reason. Cognee `remember` saves the event and `improve` runs afterward. Later rankings use recalled outcomes.
- **Visible memory.** View memory shows retrieved snippets. Offer citations highlight supporting evidence, and the guard log explains removals.
- **Agent action.** Log a follow-up with a due date. The app writes it to Cognee, runs improvement and keeps a local list cache for the sidebar.
- **The app explains its own development.** Select **How were you built?** to see the decision behind the ranking guard.

## Entire checkpoint highlight

Entire tracked Codex sessions and checkpoints were pushed to the native Entire repo `et/nbo-agent/nbo-sales-agent`. The command `entire checkpoint explain 01M9XRMH00P971KVYANQTH3V32` supplied the [excerpt loaded into memory](data/checkpoint_01M9XRMH00P971KVYANQTH3V32.md).

At checkpoint **01M9XRMH00P971KVYANQTH3V32**, a restart test showed that recall found Brightline’s rejection of Analytics Pro. The single-prompt answer omitted the rejection reason and recommended two plans Brightline already owned. That result led to structured extraction, deterministic checks and visible feedback notes.

## Run locally

Use Python 3.12 and uv. From the repository root, run

```sh
uv venv --python 3.12 --seed
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `LLM_API_KEY` in `.env` to an OpenAI key with chat and embedding access. Leave optional settings commented to use Cognee defaults. The sales agent calls gpt-4o-mini directly.

```sh
python memory_app.py load
./run.sh
```

Wait for ingestion to finish before starting the server. Open [localhost on port 8080](http://localhost:8080). The loader skips populated sales datasets and checks for existing checkpoint sources. Feedback and follow-ups appear after the first write.

### Success check — load, quit, ask

Let the load command exit. In a fresh process, run the following before starting the server.

```sh
.venv/bin/python memory_app.py ask "What plans do they own?" --account "Brightline Logistics"
```

Look for Brightline’s CRM Business and Support Desk Standard records. Start the server and ask **How were you built?** with no customer selected. The answer should cite the checkpoint above and show no offer cards.

## Three-minute demo

| Time | What to show |
| --- | --- |
| 0:00–0:35 | Start without a customer. Click **How were you built?** and point out the checkpoint ID and the restart test. |
| 0:35–1:20 | Select Verdant Health Clinics and ask **What should I offer next?** Open View memory and match an offer citation to a purchase or call note. |
| 1:20–2:00 | Switch to Brightline Logistics and ask the same question. If a rejection is on file, show the feedback note and explain why the agent may suggest waiting. |
| 2:00–2:35 | Log a dated follow-up to revisit budget at renewal. Show the task in the sidebar. |
| 2:35–3:00 | Reset the chat and ask **Prep me for my call**. Open memory and locate the saved follow-up in the new turn. |
