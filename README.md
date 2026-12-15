# NBO Sales Agent

A sales agent with **memory**. A sales rep chats with the agent about a customer; the agent remembers customers, past purchases, objections, call notes and the product catalog / offer rules in [Cognee](https://github.com/topoteretes/cognee), and recommends the **Next Best Offer (NBO)** with its reasons. It learns from rep feedback (offer accepted or rejected) and its memory survives a fresh chat or restart.

Built for Agentic AI Hackathon 2.0 (SF, Dec 15 2026): "Agents With Memory, Powered by Cognee and Entire". Coding-agent sessions are tracked with [Entire](https://entire.io).

## Sample data

All four files contain fictional data.

- [call_notes.md](data/call_notes.md) records customer objections and responses to offers.
- [catalog_offer_rules.md](data/catalog_offer_rules.md) lists products, prices, and rules for renewal offers.
- [customers.md](data/customers.md) describes customer accounts and seat counts by product.
- [purchases.csv](data/purchases.csv) tracks purchases by account, date, product, plan, seats, amount, and status.
