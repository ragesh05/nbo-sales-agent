import asyncio
import logging
import re
from contextlib import asynccontextmanager
from datetime import date, timedelta
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ConfigDict, field_validator

from nbo import agent, conversation, graph, memory

log = logging.getLogger("uvicorn.error")

# Every customer reply must land inside this budget; slow model or memory calls fall back to a
# deterministic answer built from the local snapshot.
REPLY_BUDGET = 2.7


async def accounts():
    if not app.state.names:
        hits = await memory.recall_context("", "Customer accounts and profiles", datasets=["customers"])
        app.state.names = sorted({name.strip() for hit in hits
                                  for name in re.findall(r"^## (.+)$", hit["text"], re.M)})
    return app.state.names


@asynccontextmanager
async def lifespan(app):
    app.state.names = None
    try:
        await memory.warm()
        await accounts()
    except Exception as exc:
        log.warning("Account recall failed (%s), will retry on request", type(exc).__name__)
    try:
        yield
    finally:
        await memory.drain()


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


@app.get("/console")
async def console():
    return FileResponse(memory.ROOT / "static/console.html")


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

    @field_validator("history", mode="before")
    @classmethod
    def clean_history(cls, turns):
        # The page sends card: "" for replies without an offer card; drop empty values instead of a 422.
        if not isinstance(turns, list):
            return turns
        return [{k: v for k, v in turn.items() if v not in ("", None)} for turn in turns if isinstance(turn, dict)]


class Feedback(Record):
    request_id: str | None = Field(None, exclude=True)
    title: str
    type: Literal["sell", "serve", "retain", "educate"]
    outcome: Literal["accepted", "rejected"]
    reason: str


class Followup(Record):
    text: str
    due: date


async def quick_reply(body):
    """Deterministic answer from the local snapshot: the customer's current offer, no model call."""
    try:
        result = await asyncio.wait_for(agent.current_offer(body.account), 1.0) if body.account else None
    except Exception:
        result = None
    if not result:
        return dict(answer="Thanks for your message. I can help with your cards, payments or offers. "
                          "What would you like to know?", experiences=[], memory=[], memory_notes=[], guard_log=[])
    if body.banker and result["experiences"]:
        item = result["experiences"][0]
        result["answer"] = item["type"].upper() + " · " + item["staff_actions"]
    return result


@app.post("/api/chat")
async def chat(body: Chat):
    if body.account and body.account not in await accounts():
        raise HTTPException(404, "I couldn’t find that customer. Please select one from the list.")
    try:
        result = await asyncio.wait_for(
            agent.recommend(body.account, body.message, body.history, body.banker), REPLY_BUDGET)
    except (TimeoutError, agent.RecommendationError) as exc:
        log.warning("Chat fell back to the offer summary (%s)", type(exc).__name__)
        result = await quick_reply(body)
    if not body.banker and result["experiences"] and result["experiences"][0]["title"] == "Overseas decline":
        result["answer"] += (" I’m sorry you had to call three times about a payment abroad. "
                             "You can try your card again now.")
    recorded = graph.record(result, body.account, "banker" if body.banker else "customer", body.message)
    return recorded if body.banker else conversation.customer_response(recorded)


@app.get("/api/responses")
async def responses():
    return [{k: row[k] for k in ("id", "time", "customer", "view", "message", "outcome")}
            for row in graph.recent]


@app.get("/api/responses/{request_id}")
async def response_graph(request_id: str):
    for row in graph.recent:
        if row["id"] == request_id:
            return graph.build_graph(row)
    raise HTTPException(404, "Response no longer available")


@app.post("/api/feedback")
async def feedback(body: Feedback):
    if body.account not in await accounts():
        raise HTTPException(404, "Please select a customer from the list.")
    message = agent.ACKNOWLEDGEMENT if body.outcome == "rejected" else f"You accepted {body.title}."
    if body.outcome == "accepted" and body.title == "Deposit renewal":
        records = await memory.recall_context(body.account, "Deposit maturity", datasets=["billing"])
        maturity = next((re.search(r"deposit matures in (\d+) days", h["text"]) for h in records), None)
        if not maturity:
            raise HTTPException(409, "Please check the maturity date with your banker.")
        due = memory.today() + timedelta(days=max(0, int(maturity[1]) - 7))
        await memory.remember_followup(body.account, "Deposit renewal call-back", due)
        message = agent.ACCEPTANCE[body.title] + f" Your call is scheduled for {due}."
    elif body.outcome == "accepted":
        hits = await memory.recall_context(body.account, body.title)
        campaign = next((h["text"] for h in hits if h["dataset"] == "campaigns"
                         and agent.field(h["text"], "Customer name") == body.title), None)
        if campaign:
            body.type = agent.field(campaign, "Type")
            required = agent.field(campaign, "Requires ownership")
            owned = [agent.field(h["text"], "Owned") for h in hits if h["dataset"] == "customers"]
            service = agent.field(campaign, "Type") == "serve"
            if (required and required not in owned) or not agent.campaign_allowed(
                    hits, agent.decisions(hits), body.title, service):
                raise HTTPException(409, "I couldn’t verify this offer. Please check the offer details.")
            message = agent.field(campaign, "Approval") or agent.field(campaign, "After acceptance") or message
            body.reason = "approved - applies on next statement"
        elif body.title == agent.care_field(hits, "Need") and body.type == "serve" and any(
                h["dataset"] == "playbook" and f"serve | {body.title} |" in h["text"] for h in hits):
            body.reason = "resolved"
            message = agent.care_field(hits, "Resolution", agent.care_field(hits, "Customer offer"))
            if message.endswith("?"):
                message = "Thanks, your issue has been resolved."
        elif body.type == "serve":
            raise HTTPException(409, "I couldn’t verify this service request.")
        elif body.title == agent.care_field(hits, "Need"):
            message = agent.care_field(hits, "After acceptance", agent.care_field(hits, "Resolution", message))
    if body.outcome == "accepted" and body.title != "Deposit renewal":
        message = agent.ACCEPTANCE.get(body.title, message)
    await memory.remember_feedback(**body.model_dump())
    graph.feedback(body)
    return {"saved": True, "message": message}


@app.post("/api/followup")
async def followup(body: Followup):
    await memory.remember_followup(**body.model_dump(mode="json"))
    return {"saved": True}


@app.get("/api/followups")
async def followups(account: str):
    rows = {}
    for hit in await memory.recall_context(account, "scheduled follow-ups", datasets=["followups"]):
        name, _, body = hit["text"].strip().partition("\n")
        if name.casefold() == f"account: {account}".casefold():
            match = re.search(r"scheduled for (\d{4}-\d\d-\d\d): (.*)", body, re.S)
            if match:
                rows[match.groups()] = None
    return [dict(due=d, text=t) for d, t in sorted(rows)]


@app.get("/api/greeting")
async def greeting(customer: str):
    if customer not in await accounts():
        raise HTTPException(404, "Unknown customer")
    return conversation.customer_response(graph.record(await agent.greeting(customer), customer, "greeting"))


@app.get("/api/campaigns")
async def campaigns():
    return dict(today=memory.today(), campaigns=[
        dict(title=agent.field(c, "Customer name"), summary=agent.field(c, "Customer offer"),
             eligibility=agent.field(c, "Eligibility"))
        for c in await memory.campaigns("All live campaigns")])


@app.post("/api/launch")
async def launch():
    await memory.launch()
    return await campaigns()


@app.post("/api/reset")
async def reset():
    await memory.reset()
    graph.recent.clear()
    agent.clear_conversations()
    return {"today": memory.today()}
