# Next Best Experience - Banking

Harbor & Pine Bank is fictional. Choose a demo profile and ask a question in your own words. Expand “Why this? · memory used” to see recalled records and blocked actions. The dropdown simulates login.

| Customer | Expected priority |
| --- | --- |
| Aisha Khan | Salaried Voyager cardholder. Unblock the card, apologize by SMS, waive the decline fee and pause upgrades and surveys. Consider no-FX-fee travel later. |
| Omar Haddad | Retain Haddad Spice Traders with next-day settlement and optional working capital through the relationship manager. |
| Priya Raman | Move the due date to the 25th and waive the late fee. Stop car-loan promotions. Consider savings after a pay rise. |
| Mr. Venkat Rao | One banker call a week before maturity about a low-risk deposit renewal ladder. |

## Hero scenario

1. Open Bank console and reset. Select Aisha and ask “Can you waive the annual fee on my travel card?” Check Why this for “Remembered your request”. The decline fee is separate.
2. Start a new chat. No annual waiver is available yet. Launch the campaign in Bank console to advance the clock 30 days.
3. Click New chat as Aisha. The greeting prioritizes the unresolved decline and presents the requested benefit. Inspect the customer_requests and campaigns badges. Either decision suppresses repeat greetings for this campaign, including after restart.
4. Try the other customers. Switch to Banker view to review an unsent message or phone script from care memory. Reset clears requests, campaigns, feedback, follow-ups and the simulated date in data_runtime/clock.json.

Cognee retrieves the chat and complaint logs, account and transaction notes, profiles, five components and playbook at runtime. The model identifies unmet requests. Each request supplies the search text for campaign recall. GPT-4o-mini judges fit and Python checks permissions, service priority and prior decisions. All records are synthetic. No messages or transactions are executed.

[McKinsey’s NBX article](https://www.mckinsey.com/capabilities/growth-marketing-and-sales/our-insights/next-best-experience-how-ai-can-power-every-customer-interaction) reports potential gains of 15–20% higher CSAT, 5–8% revenue uplift and 20–30% lower cost to serve. These are industry estimates. This demo does not measure business impact.

## Run locally

Use the configured virtual environment and Cognee and OpenAI credentials. Stop the server with `fuser -k 8080/tcp` before loading local memory.

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python memory_app.py load
./run.sh
```

Open http://localhost:8080. Loading refreshes the static banking datasets. Checkpoints remain in build_history. Ask “How were you built?” for the original checkpoint.

FastAPI retrieves Cognee CHUNKS on each chat turn. The model extracts component-tagged signals and answers the question. Python selects at most one action from the recalled playbook. The demo records preferences and call-back requests without contacting customers or executing transactions.

POST /api/chat takes account, message and optional history. POST /api/feedback takes account, title, type, outcome (accepted or rejected) and reason. POST /api/followup takes account, text and an ISO due date. Both writes use Cognee remember and improve. GET /api/followups?account=... recalls scheduled tasks.

Run tests with `.venv/bin/python -m unittest discover -s tests`.

## Design decision: component-ordered NBX guard

We tried sales-style single-offer ranking. We learned that billing fixes and customer care must come first in banking. Financial stress and consent must outrank sales, and customers need to see which records shaped a recommendation.

We changed the Python guard to check billing disputes and care complaints first, then spending stress, marketing permissions, ownership and recent rejections. Only then can spending signals support a sale. CX supplies sentiment and contact preferences. Each card includes component tags and citations to the recalled snippets.

Marketing records use an explicit channel allowlist. Opt-outs override it. A rejection blocks the same playbook title for 90 days unless marketing documents a later change in the form `Change: Product title | YYYY-MM-DD | reason`.
