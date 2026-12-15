import asyncio
import logging
import re
from contextlib import asynccontextmanager
from datetime import date, timedelta
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ConfigDict

from nbo import agent, memory

log = logging.getLogger("uvicorn.error")


async def recall(dataset, query):
    cognee = memory.cognee
    if dataset not in {d.name for d in await cognee.datasets.list_datasets()}:
        return []
    return await memory.recall(query, datasets=[dataset], query_type=cognee.SearchType.CHUNKS,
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
        names = await asyncio.wait_for(accounts(), 45)
        if names:
            await memory.recall_context(names[0], "Service needs", datasets=memory.FILES)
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
        return JSONResponse({"detail": "That took longer than expected. Please try again in a moment."}, 504)
    except Exception as exc:
        log.error("%s failed (%s)", request.url.path, type(exc).__name__)
        return JSONResponse({"detail": "I couldn’t reach the banking service. Please try again shortly."}, 503)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    error = exc.errors()[0]
    if error["loc"][-1] == "message":
        return JSONResponse({"detail": "Please enter a message."}, 422)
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
    banker: bool = False
    account: str = Field(min_length=0)
    message: str
    history: list[dict[str, str]] = []


class Feedback(Record):
    title: str
    type: Literal["sell", "serve", "retain", "educate"]
    outcome: Literal["accepted", "rejected"]
    reason: str


class Followup(Record):
    text: str
    due: date


@app.post("/api/chat")
async def chat(body: Chat):
    if body.account and body.account not in await accounts():
        raise HTTPException(404, "I couldn’t find that customer. Please select one from the list.")
    return await agent.recommend(body.account, body.message, body.history, body.banker)


@app.post("/api/feedback")
async def feedback(body: Feedback):
    if body.account not in await accounts():
        raise HTTPException(404, "Please select a customer from the list.")
    message = "Thanks, I’ve saved your preference."
    if body.outcome == "accepted" and body.title == "Deposit renewal":
        records = await memory.recall_context(body.account, "Deposit maturity", datasets=["billing"])
        maturity = next((re.search(r"deposit matures in (\d+) days", h["text"]) for h in records), None)
        if not maturity:
            raise HTTPException(409, "Please check the maturity date with your banker.")
        due = memory.today() + timedelta(days=max(0, int(maturity[1]) - 7))
        await memory.remember_followup(body.account, "Deposit renewal call-back", due)
        message = f"Your banker call-back is scheduled for {due}."
    elif body.outcome == "accepted":
        hits = await memory.recall_context(body.account, body.title)
        campaign = next((h["text"] for h in hits if h["dataset"] == "campaigns"
                         and agent.field(h["text"], "Customer name") == body.title), None)
        if campaign:
            required = agent.field(campaign, "Requires ownership")
            owned = [agent.field(h["text"], "Owned") for h in hits if h["dataset"] == "customers"]
            service = agent.field(campaign, "Type") == "serve"
            if (required and required not in owned) or not agent.campaign_allowed(
                    hits, agent.decisions(hits), body.title, service):
                raise HTTPException(409, "I couldn’t verify this offer. Please ask a banker to review it.")
            message = body.title + " is now applied."
    await memory.remember_feedback(**body.model_dump())
    return {"saved": True, "message": message}


@app.post("/api/followup")
async def followup(body: Followup):
    await memory.remember_followup(**body.model_dump(mode="json"))
    return {"saved": True}


@app.get("/api/followups")
async def followups(account: str):
    rows = {}
    for hit in await recall("followups", account + " scheduled follow-ups"):
        name, _, body = hit.text.strip().partition("\n")
        if name.casefold() == f"account: {account}".casefold():
            match = re.search(r"scheduled for (\d{4}-\d\d-\d\d): (.*)", body, re.S)
            if match:
                rows[match.groups()] = None
    return [dict(due=d, text=t) for d, t in sorted(rows)]


@app.get("/api/greeting")
async def greeting(customer: str):
    if customer not in await accounts():
        raise HTTPException(404, "Unknown customer")
    return await agent.greeting(customer)


@app.get("/api/campaigns")
async def campaigns():
    return dict(today=memory.today(), campaigns=await memory.campaigns("All live campaigns"))


@app.post("/api/launch")
async def launch():
    await memory.launch()
    return await campaigns()


@app.post("/api/reset")
async def reset():
    await memory.reset()
    return {"today": memory.today()}
