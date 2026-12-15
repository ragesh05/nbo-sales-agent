Checkpoint 01M9XRMH00P971KVYANQTH3V32

I was built with Cognee memory and a Python ranking guard so account ownership and rep feedback constrain recommendations.

We tried a single prompt with prose rules. After a restart, Cognee recalled Brightline’s rejection of Analytics Pro and the model omitted it, but it never explained why. It also suggested CRM Business and Support Desk Standard, both already owned.

We learned that retrieving a fact does not guarantee the model will apply or explain it. We split the work into account-state extraction from recalled snippets and candidate ranking against the catalog. A deterministic Python guard checks ownership, rejections and citations before offers reach the rep. Feedback notes show what influenced the result.

Files changed were README.md, nbo/agent.py, nbo/memory.py and static/index.html.
