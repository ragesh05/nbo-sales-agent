import asyncio
from functools import wraps
from time import monotonic
import json
import logging
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
import cognee
from cognee.modules.retrieval.exceptions.exceptions import NoDataError

DATA = ROOT / "data"
FILES = {
    "customers": "customers.md",
    **{name: f"{name}.md" for name in ("billing", "marketing", "cx", "care", "spending", "chat_complaint_logs", "account_transaction_notes")},
    "playbook": "nbx_playbook.md",
}


DATASETS = {**FILES, "customer_requests": None, "campaigns": None, "feedback": None, "followups": None, "build_history": "checkpoint_*.md"}


async def recall_build(question):
    hits = await recall(question, datasets=["build_history"],
                               query_type=cognee.SearchType.CHUNKS,
                               auto_route=False, scope="graph")
    return [{"id": f"S{i}", "dataset": "build_history", "text": hit.text.strip()}
            for i, hit in enumerate(hits, 1)]


async def load_all(refresh=False):
    existing = {d.name: d.id for d in await cognee.datasets.list_datasets()}
    if refresh:
        for name in (FILES.keys() | {"build_history"}) & existing.keys():
            await cognee.datasets.empty_dataset(existing.pop(name))
    retired = ("accounts", "transactions", "tickets", "channels", "offers",
               "purchases", "interactions", "catalog")
    if existing.keys() & set(retired):
        for name in ("customers", "playbook", *retired):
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
    if dataset in FILES and dataset != "playbook":
        header, *sections = re.split(r"(?m)(?=^## )", text)
        if sections:
            for section in sections:
                if section.splitlines()[0][3:].strip().casefold() == key:
                    return (header + section).strip()
            return ""
        return ""
    if dataset in ("feedback", "followups", "customer_requests"):
        return text if text.split("\n", 1)[0].casefold() == f"account: {key}" else ""
    if dataset not in ("playbook", "campaigns"):
        return ""
    return text


_profiles = {}
_write_lock = asyncio.Lock()


def serialized(fn):
    @wraps(fn)
    async def wrapped(*args, **kwargs):
        async with _write_lock:
            return await fn(*args, **kwargs)
    return wrapped


async def recall(*args, **kwargs):
    for attempt in range(2):
        try:
            return await asyncio.wait_for(cognee.recall(*args, **kwargs), 12)
        except NoDataError:
            # A dataset can be visible before its first chunk has been indexed.
            if attempt:
                raise
            async with _write_lock:
                await asyncio.sleep(.1)
        except (RuntimeError, TimeoutError, ConnectionError):
            if attempt:
                raise
            await asyncio.sleep(.25)


log = logging.getLogger("uvicorn.error")


async def recall_context(account: str, question: str, *, datasets=None) -> list[dict[str, str]]:
    start = monotonic()
    available = {d.name for d in await cognee.datasets.list_datasets()}
    names = [d for d in (DATASETS if datasets is None else datasets)
             if d != "build_history" and d in available]
    query = f"{account} {question}".strip()

    async def fetch(dataset):
        static = account and dataset in FILES and dataset != "playbook"
        key = (account.casefold(), dataset)
        if static and key in _profiles and monotonic() < _profiles[key][0]:
            return _profiles[key][1]
        then = monotonic()
        hits = await recall(
            f"feedback outcomes for {account}" if dataset == "feedback" else query,
            datasets=[dataset],
            top_k=4 if dataset in FILES else 100,
            query_type=cognee.SearchType.CHUNKS,
            auto_route=False,
            scope="graph",
        )
        log.info("recall %s %.2fs (%d chunks)", dataset, monotonic() - then, len(hits))
        texts = [hit.text.strip() for hit in hits]
        if static and texts:
            # A single profile chunk can cover multiple customers. Filter again on every read.
            for name in re.findall(r"^## (.+)$", "\n".join(texts), re.M):
                _profiles[name.casefold(), dataset] = (monotonic() + 120, texts)
        return texts

    batches = await asyncio.gather(*(fetch(d) for d in names))
    log.info("context total %.2fs", monotonic() - start)
    snippets = []
    for dataset, texts in zip(names, batches):
        for text in texts:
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
    # Keep repeated demo requests distinct in Cognee's content-addressed index after reset.
    stamp = f"Recorded: {datetime.now(timezone.utc).isoformat()}\n" if dataset == "customer_requests" else ""
    record = f"Account: {account}\n{stamp}On {today().isoformat()}, {message}"
    await save(dataset, record)


@serialized
async def save(dataset, record):
    start = monotonic()
    await cognee.remember(record, dataset_name=dataset, self_improvement=False)
    log.info("remember %s %.2fs", dataset, monotonic() - start)
    start = monotonic()
    try:
        await cognee.improve(dataset=dataset)
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Saved record but could not improve %s (%s)", dataset, type(exc).__name__
        )
    finally:
        log.info("improve %s %.2fs", dataset, monotonic() - start)


async def remember_feedback(account, title, type, outcome, reason):
    await _record("feedback", account, f"the outcome for {type}: {title} was {outcome} because {reason}.")


async def remember_followup(account, text, due):
    await _record("followups", account, f"a follow-up was scheduled for {due}: {text}")


CLOCK = ROOT / "data_runtime/clock.json"


def today():
    return date.fromisoformat(json.loads(CLOCK.read_text())["today"]) if CLOCK.exists() else date.today()


async def launch():
    day = today() + timedelta(days=30)
    CLOCK.parent.mkdir(exist_ok=True)
    await save("campaigns", f"Campaign TRAVEL-FEE-WAIVE launched {day}: Voyager Travel Card annual fee "
               "($95) waived for one year for existing cardholders with marketing consent; apply on request.\n"
               "Customer name: Annual fee waiver on your Voyager Travel Card\n"
               "Customer offer: Would you like us to waive your $95 annual fee for one year?\n"
               "Type: serve\nRequires ownership: Voyager Travel Card")
    tmp = CLOCK.with_suffix(".tmp")
    tmp.write_text(json.dumps({"today": str(day)}))
    tmp.replace(CLOCK)


@serialized
async def reset():
    CLOCK.with_name("followups.jsonl").unlink(missing_ok=True)
    for dataset in await cognee.datasets.list_datasets():
        if dataset.name in {"campaigns", "customer_requests", "feedback", "followups"}:
            if await cognee.datasets.list_data(dataset.id):
                await cognee.datasets.empty_dataset(dataset.id)
    CLOCK.unlink(missing_ok=True)


async def campaigns(query):
    if "campaigns" not in {d.name for d in await cognee.datasets.list_datasets()}:
        return []
    hits = await recall(query, datasets=["campaigns"], query_type=cognee.SearchType.CHUNKS,
                               auto_route=False, scope="graph", top_k=100)
    return [h.text.strip() for h in hits]
