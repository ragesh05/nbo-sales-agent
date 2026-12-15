"""Process-local response history for the bank console."""
from collections import deque
from datetime import datetime, timezone
from uuid import uuid4

recent = deque(maxlen=30)


def record(result, customer, view, message=""):
    card = next(iter(result.get("experiences", [])), None)
    request_id = uuid4().hex
    recent.appendleft(dict(
        id=request_id, time=datetime.now(timezone.utc).isoformat(),
        customer=customer, view=view, message=message,
        memory=[dict(id=h.get("id") or f"S{i}", dataset=h["dataset"],
                     text=" ".join(h["text"].split())[:160])
                for i, h in enumerate(result.get("memory", []), 1)],
        guard_log=result.get("guard_log", []),
        experience={k: card[k] for k in ("title", "type")} if card else None,
        outcome=None))
    return dict(result, request_id=request_id)


def feedback(body):
    for row in recent:
        if body.request_id and row["id"] != body.request_id:
            continue
        if row["customer"] == body.account and (row["experience"] or {}).get("title") == body.title:
            row["outcome"] = body.outcome
            break


# Guard messages describe reasons, not individual source IDs.
BLOCKS = {
    "care": ("dispute", "complaint", "service need", "support need"),
    "marketing": ("consent", "marketing restrictions", "no matching campaign"),
    "customers": ("already owned",),
    "feedback": ("rejected within",),
    "spending": ("financial stress", "spending need"),
    "billing": ("financial stress",),
}


def build_graph(row):
    nodes, edges = [], []

    def node(key, label, kind, dataset=None):
        nodes.append(dict(id=key, label=label, kind=kind, dataset=dataset))

    def link(source, target, label):
        edges.append({"from": source, "to": target, "label": label})

    node("customer", row["customer"] or "All customers", "customer")
    logs = row["guard_log"]
    reasons = " ".join(logs).lower()
    for hit in row["memory"]:
        key, dataset = hit["id"], hit["dataset"]
        node(key, hit["text"], "memory", dataset)
        link("customer", key, "remembered")
        blocked = any(term in reasons for term in BLOCKS.get(dataset, ()))
        link(key, "decision", "blocked by" if blocked else "matched")
    if not row["memory"]:
        link("customer", "decision", "no recall")
    node("decision", "\n".join(logs) or "No guard log", "decision")
    card = row["experience"]
    label = f'{card["type"]} · {card["title"]}' if card else "No offer"
    if row["outcome"]:
        label += " · " + row["outcome"]
    node("experience", label, "experience")
    link("decision", "experience", "offered" if card else "held")
    return dict(nodes=nodes, edges=edges)
