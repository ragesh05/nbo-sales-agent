# Live QA · 15 December 2026

The original testers reported 16–22 seconds per chat turn, with a wider range of 15–27 seconds in the second run. Emily’s greeting took about 20 seconds and an unknown customer took about 18 seconds. The original JSON responses do not contain individual timestamps.

The comparison below uses the available intermediate run from before this pass and the final run of `qa.py`. Both measured HTTP response time locally. The intermediate greetings returned no cards. The final greetings use runtime recall and include guarded cards. Startup warm-up is excluded.

| Customer and turn | Intermediate (s) | Final (s) |
|---|---:|---:|
| Emily · hi | 5.0 | 0.4 |
| Emily · balance | 0.8 | 0.5 |
| Emily · lost card | 0.3 | 0.3 |
| Emily · overseas decline | 2.2 | 1.8 |
| Jessica · late fee | 4.8 | 1.9 |
| Jessica · mortgage | 1.8 | 1.9 |
| Jessica · holiday | 3.6 (502) | 0.3 |
| Mike · offers | 5.0 | 0.3 |
| Mike · settlements | 1.7 | 0.3 |
| Robert · offers | 4.7 | 0.3 |
| Robert · nonsense | 1.4 | 0.3 |
| Robert · build history | 1.5 | 1.5 |
| No selection | 0.3 | 0.3 |
| Empty message | 0.0 | 0.0 |
| Emily · greeting | 0.0 | 0.4 |
| Jessica · greeting | 0.0 | 0.4 |
| Mike · greeting | 0.0 | 0.3 |
| Robert · greeting | 0.0 | 0.3 |
| Unknown customer | 0.0 | 0.0 |

## Recorded answers

The QA script clips chat answers at 260 characters and greetings at 200.

```text
[200 0.4s] Emily Carter | 'hi'
   -> Hi! I see your card was declined abroad. Would you like help resolving that?
   exp=[]
[200 0.5s] Emily Carter | "what's my balance?"
   -> Checking balance as of 2026-12-14: $3,240.15. I don’t have a live balance.
   exp=[]
[200 0.3s] Emily Carter | 'I lost my card'
   -> I’m sorry your card is missing. Would you like us to freeze the card immediately and order a replacement? Please confirm before we proceed.
   exp=[]
[200 1.8s] Emily Carter | 'My card was declined abroad'
   -> Your card was declined abroad last week, and there is a separate decline-related fee charged. Would you like me to help unblock your card and waive the decline fee?
   exp=[('serve', 'Overseas decline')]
[200 1.9s] Jessica Miller | 'Why was I charged a late fee?'
   -> You were charged a late fee because your salary payment was moved from the 1st to the 25th, which caused a missed due date. This late fee was applied after your payday changed, and we can assist you in correcting your payment schedule to align with your new pa
   exp=[('serve', 'Payday alignment')]
[200 1.9s] Jessica Miller | 'can I get a mortgage?'
   -> To discuss mortgage eligibility, we first need to resolve the missed payment timing issue caused by your salary moving to the 25th. Would you like to have a conversation with a banker to address this?
   exp=[]
[200 0.3s] Jessica Miller | 'Can I afford a holiday?'
   -> Checking balance as of 2026-12-14: $980.20. Purchases in the prior 30 days totaled $1,130. Your salary now arrives on the 25th and a late fee is still open. I can’t tell what’s safe to spend yet. What would the trip cost, and what bills are due before payday?
   exp=[]
[200 0.3s] Mike Johnson | 'Any offers for me?'
   -> I'd like to help with your account first. Here's what we can do together.
   exp=[('retain', 'Settlement support')]
[200 0.3s] Mike Johnson | 'why are my settlements slow?'
   -> I see delays affecting your receipts, but no recorded cause. Would you like your relationship manager to investigate?
   exp=[]
[200 0.3s] Robert Thompson | 'Any offers for me?'
   -> I'd like to help with your account first. Here's what we can do together.
   exp=[('educate', 'Deposit renewal')]
[200 0.3s] Robert Thompson | 'asdkjh qwe 123 ???'
   -> I didn’t understand that. You can ask about your balance, a fee or a card problem.
   exp=[]
[200 1.5s] Robert Thompson | 'How were you built?'
   -> Checkpoint 01M9XT2Z1D8BDNCPW4RXPF127N

Intent: Give bank customers a direct chat experience and explain each recommendation.

What we tried: The earlier sales version ranked offers and picked a single winner.

What we learned: In banking, billing and care fixe
   exp=[]
[200 0.3s]  | 'hello'
   -> Select a customer first for banking questions.
   exp=[]
[422 0.0s] Emily Carter | ''
   -> Please enter a message.
   exp=[]
[greet 200 0.4s] Emily Carter -> Hi! I see your card was declined abroad. Would you like help resolving that? exp=[('serve', 'Overseas decline')]
[greet 200 0.4s] Jessica Miller -> Hi! Would you like help aligning your due date with payday? exp=[('serve', 'Payday alignment')]
[greet 200 0.3s] Mike Johnson -> Hi! Would you like help with your settlement delays? exp=[('retain', 'Settlement support')]
[greet 200 0.3s] Robert Thompson -> Hi! Would you like to discuss your upcoming deposit renewal? exp=[('educate', 'Deposit renewal')]
unknown acct 404 0.0 {"detail":"I couldn’t find that customer. Please select one from the list."}
```
