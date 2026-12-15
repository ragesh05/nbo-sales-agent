import csv
import logging
import re
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
import cognee

DATA = ROOT / "data"
FILES = {
    "customers": "customers.md",
    "accounts": "accounts_products.csv",
    "transactions": "transactions_life_events.md",
    "tickets": "service_tickets.md",
    "channels": "channel_preferences.md",
    "offers": "offer_history.md",
    "playbook": "nbx_playbook.md",
}


DATASETS = {**FILES, "feedback": None, "followups": None, "build_history": "checkpoint_*.md"}


async def recall_build(question):
    hits = await cognee.recall(question, datasets=["build_history"],
                               query_type=cognee.SearchType.CHUNKS,
                               auto_route=False, scope="graph")
    return [{"id": f"S{i}", "dataset": "build_history", "text": hit.text.strip()}
            for i, hit in enumerate(hits, 1)]


async def load_all():
    existing = {d.name: d.id for d in await cognee.datasets.list_datasets()}
    if existing.keys() & {"purchases", "interactions", "catalog"}:
        # Replace the shared profile dataset before retiring legacy markers.
        for name in ("customers", "purchases", "interactions", "catalog"):
            if name in existing:
                await cognee.datasets.empty_dataset(existing.pop(name))
    files = [(name, DATA / filename) for name, filename in FILES.items()]
    files.extend(("build_history", p) for p in sorted(DATA.glob(DATASETS["build_history"])))
    for dataset, path in files:
        if dataset in existing:
            if dataset == "build_history":
                if any(path.name in hit["text"] for hit in await recall_build(path.name)):
                    continue
            elif await cognee.datasets.list_data(existing[dataset]):
                continue
        text = f"Source: {path.name}\n{path.read_text(encoding='utf-8')}"
        await cognee.remember(text, dataset_name=dataset, self_improvement=False)
        print(f"Loaded {path.name} into {dataset}", flush=True)


def _account_excerpt(dataset, text, account):
    # Keep source labels and shared headers from multi-account chunks.
    key = account.casefold()
    if dataset in ("customers", "transactions", "tickets", "channels", "offers"):
        header, *sections = re.split(r"(?m)(?=^## )", text)
        if sections:
            for section in sections:
                if section.splitlines()[0][3:].strip().casefold() == key:
                    return (header + section).strip()
            return ""
    if dataset == "accounts":
        lines = text.splitlines()
        rows = [line for line in lines if len(row := next(csv.reader([line]))) > 1
                and row[0].casefold() == key]
        header = [line for line in lines if line.startswith(("Source:", "customer,product,"))]
        return "\n".join(header + rows) if rows else ""
    if dataset in ("feedback", "followups"):
        return text if text.split("\n", 1)[0].casefold() == f"account: {key}" else ""
    if dataset != "playbook":
        return ""
    return text


async def recall_context(account: str, question: str) -> list[dict[str, str]]:
    available = {d.name for d in await cognee.datasets.list_datasets()}
    snippets = []
    for dataset in DATASETS:
        if dataset == "build_history" or dataset not in available:
            continue
        hits = await cognee.recall(
            f"feedback outcomes for {account}" if dataset == "feedback" else f"{account} {question}".strip(),
            datasets=[dataset],
            query_type=cognee.SearchType.CHUNKS,
            auto_route=False,
            scope="graph",
        )
        for hit in hits:
            text = hit.text.strip()
            if dataset == "customers" and not account:
                names = re.findall(r"^## (.+)$", text, re.M)
                matches = [n for n in names if n.casefold() in question.casefold()]
                if len(matches) == 1:
                    account = matches[0]
            if account:
                text = _account_excerpt(dataset, text, account)
            if text:
                snippets.append({"dataset": dataset, "text": text})
    return snippets


async def _record(dataset, account, message):
    record = f"Account: {account}\nOn {date.today().isoformat()}, {message}"
    await cognee.remember(record, dataset_name=dataset, self_improvement=False)
    try:
        await cognee.improve(dataset=dataset)
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Saved record but could not improve %s (%s)", dataset, type(exc).__name__
        )


async def remember_feedback(account, title, type, outcome, reason):
    await _record("feedback", account, f"the outcome for {type}: {title} was {outcome} because {reason}.")


async def remember_followup(account, text, due):
    await _record("followups", account, f"a follow-up was scheduled for {due}: {text}")
