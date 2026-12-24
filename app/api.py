"""HTTP API. Run: uvicorn app.api:app

Submitted files are read as text. Nothing in them is executed, opened or downloaded, and nothing is stored.
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from skillguard import __version__
from skillguard.predict import DISCLAIMER, ModelMissing, assess, load_model
from skillguard.stress import stress_one

MAX_BODY = 2_000_000
Policy = Literal["personal", "enterprise", "high_security"]
app = FastAPI(title="SkillGuard", version=__version__, description=DISCLAIMER)


class BodyLimit:
    """Stop reading a request once it passes MAX_BODY, whatever its headers claim."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        body, more = b"", True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return None
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > MAX_BODY:
                r = JSONResponse({"detail": "Too large to read. Review this file by hand.",
                                  "level": "review"}, 413)
                return await r(scope, receive, send)
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        return await self.app(scope, replay, send)


app.add_middleware(BodyLimit)


class Skill(BaseModel):
    text: str = Field(description="Contents of a SKILL.md file")
    policy: Policy = "personal"


@app.exception_handler(RequestValidationError)
async def invalid(_: Request, e: RequestValidationError) -> JSONResponse:
    """The default handler repeats the submitted content. This one names only the field and the problem."""
    detail = [{"field": ".".join(map(str, x["loc"])), "problem": x["msg"]} for x in e.errors()]
    return JSONResponse({"detail": detail}, 422)


@app.exception_handler(ModelMissing)
async def missing(_: Request, e: ModelMissing) -> JSONResponse:
    return JSONResponse({"detail": str(e)}, 503)


@app.get("/health")
def health() -> dict:
    _, meta = load_model()
    return {"status": "ok", "model": meta["model"], "trained_on": meta["trained_on"]}


@app.post("/assess")
def assess_text(skill: Skill) -> dict:
    return assess(skill.text, skill.policy)


@app.post("/assess-file")
async def assess_file(request: Request, policy: Policy = "personal") -> dict:
    """Send the raw file as the request body. No file name is accepted, so there is no path to abuse."""
    return await run_in_threadpool(assess, await request.body(), policy)


@app.post("/stress")
def stress(skill: Skill) -> dict:
    """Whether the review decision survives common disguises. Returns numbers, never the disguised text."""
    return stress_one(skill.text, assess, skill.policy)
