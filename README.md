# NBO Sales Agent

A sales agent with **memory**. A sales rep chats with the agent about a customer; the agent remembers customers, past purchases, objections, call notes and the product catalog / offer rules in [Cognee](https://github.com/topoteretes/cognee), and recommends the **Next Best Offer (NBO)** with its reasons. It learns from rep feedback (offer accepted or rejected) and its memory survives a fresh chat or restart.

Built for Agentic AI Hackathon 2.0 (SF, Dec 15 2026): "Agents With Memory, Powered by Cognee and Entire". Coding-agent sessions are tracked with [Entire](https://entire.io).

## Sample data

All four files contain fictional data.

- [call_notes.md](data/call_notes.md) records customer objections and responses to offers.
- [catalog_offer_rules.md](data/catalog_offer_rules.md) lists products, prices, and rules for renewal offers.
- [customers.md](data/customers.md) describes customer accounts and seat counts by product.
- [purchases.csv](data/purchases.csv) tracks purchases by account, date, product, plan, seats, amount, and status.

## Design decision: memory-guarded ranking

We first asked one prompt to interpret recalled snippets, rank offers and explain feedback. After a restart, Cognee returned Nell’s objection to Analytics Pro for 60 users at Brightline Logistics. She wanted no new spend before the January renewal. The model omitted Analytics but never explained why. It also recommended two plans Brightline already owned, CRM Business (80 seats) and Support Desk Standard (20 seats).

Feedback now gets its own account-specific Cognee query. A first JSON call extracts current entitlements, feedback events, objections, preferences and budget notes with source IDs. A second call proposes offers from that state and the recalled catalog.

Python removes owned product and plan pairs while allowing upgrades. It also removes products rejected within 90 days unless the extracted state cites a resolving change. Follow-ons for accepted products gain 10 points up to 100. Python sorts the remaining offers, prepends a memory sentence for each feedback event and logs removals for the expandable guard details. These checks depend on the completeness of recall and extraction.
