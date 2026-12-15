import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ConfigDict

from nbo import agent, memory

log = logging.getLogger("uvicorn.error")
cache = memory.ROOT / "data_runtime/followups.jsonl"


async def recall(dataset, query):
    cognee = memory.cognee
    if dataset not in {d.name for d in await cognee.datasets.list_datasets()}:
        return []
    return await cognee.recall(query, datasets=[dataset], query_type=cognee.SearchType.CHUNKS,
                               auto_route=False, scope="graph")


async def accounts():
    if app.state.names is None:
        hits = await recall("customers", "Customer accounts and profiles")
        app.state.names = sorted({name.strip() for hit in hits
                                  for name in re.findall(r"^## (.+)$", hit.text, re.M)})
    return app.state.names


@asynccontextmanager
async def lifespan(app):
    app.state.names = None
    try:
        await asyncio.wait_for(accounts(), 45)
    except Exception as exc:
        log.warning("Account recall failed (%s), will retry on request", type(exc).__name__)
    yield


app = FastAPI(lifespan=lifespan)
app.get("/api/accounts")(accounts)


@app.middleware("http")
async def errors(request, call_next):
    try:
        return await asyncio.wait_for(call_next(request), 120)
    except agent.RecommendationError as exc:
        log.error("Recommendation failed: %s", exc)
        return JSONResponse({"detail": str(exc)}, 502)
    except TimeoutError:
        log.warning("Timeout on %s", request.url.path)
        return JSONResponse({"detail": "Operation timed out. Check memory before retrying."}, 504)
    except Exception as exc:
        log.error("%s failed (%s)", request.url.path, type(exc).__name__)
        return JSONResponse({"detail": "Request failed. Check Cognee and model configuration."}, 503)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    error = exc.errors()[0]
    return JSONResponse({"detail": f"{error['loc'][-1]} is invalid or missing."}, 422)


@app.get("/")
async def index():
    return FileResponse(memory.ROOT / "static/index.html")


@app.get("/api/health")
async def health():
    return {"status": "ok"}


class Record(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, str_min_length=1)
    account: str


class Chat(Record):
    account: str = Field(min_length=0)
    message: str
    history: list[dict[str, str]] = []


class Feedback(Record):
    offer: str
    outcome: Literal["accepted", "rejected"]
    reason: str


class Followup(Record):
    text: str
    due: date


@app.post("/api/chat")
async def chat(body: Chat):
    return await agent.recommend(body.account, body.message, body.history)


@app.post("/api/feedback")
async def feedback(body: Feedback):
    await memory.remember_feedback(**body.model_dump())
    return {"saved": True}


@app.post("/api/followup")
async def followup(body: Followup):
    await memory.remember_followup(**body.model_dump(mode="json"))
    try:
        cache.parent.mkdir(exist_ok=True)
        with cache.open("a", encoding="utf8") as stream:
            stream.write(body.model_dump_json() + "\n")
    except OSError:
        log.warning("Could not update follow-up display cache")
    return {"saved": True}


@app.get("/api/followups")
async def followups(account: str):
    rows = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf8").splitlines():
            try:
                item = Followup.model_validate_json(line)
            except ValueError:
                continue
            if item.account == account:
                rows[item.due.isoformat(), item.text] = None
    for hit in await recall("followups", account + " scheduled follow-ups"):
        name, _, body = hit.text.strip().partition("\n")
        if name.casefold() == f"account: {account}".casefold():
            match = re.search(r"scheduled for (\d{4}-\d\d-\d\d): (.*)", body, re.S)
            if match:
                rows[match.groups()] = None
    return [dict(due=d, text=t) for d, t in sorted(rows)]
