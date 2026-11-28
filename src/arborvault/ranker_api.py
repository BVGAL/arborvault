"""The section ranker as a small internal service.

The engine sends the sections of one document version once (``PUT /v1/indexes/{key}``)
and then asks questions about it (``POST /v1/indexes/{key}/rank``). An index is derived
data: it can be dropped at any time and the engine sends the sections again. The
service holds document text in memory, so it belongs on an internal network and does
not start without the secret it shares with the engine (``RANKER_TOKEN``).
"""

import hmac
import os
import re
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .ranker_client import shared_token

KEY = re.compile(r"[a-f0-9]{64}")


class SectionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=64)
    title: str = Field(max_length=2000)
    content: str = Field(min_length=1)


class IndexBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sections: list[SectionBody] = Field(min_length=1, max_length=50000)


class RankBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)


def create_ranker_app(pipeline=None, token=None, capacity=None):
    @asynccontextmanager
    async def lifespan(app):
        shared_token(secret)  # before any model is loaded
        if app.state.pipeline is None:
            from .ranker_models import default_pipeline

            app.state.pipeline = default_pipeline()
        yield

    app = FastAPI(title="ArborVault ranker", lifespan=lifespan)
    app.state.pipeline = pipeline
    secret = token if token is not None else os.getenv("RANKER_TOKEN", "")
    limit = capacity or int(os.getenv("RANKER_INDEXES", "8"))
    indexes, lock = OrderedDict(), threading.Lock()

    def check(key, authorization):
        supplied = authorization.removeprefix("Bearer ")
        if not hmac.compare_digest(supplied.encode(), secret.encode()):
            raise HTTPException(401, "Invalid ranker credential")
        if not KEY.fullmatch(key):
            raise HTTPException(422, "Invalid index key")

    @app.get("/healthz")
    def health():
        return {"status": "ok", "indexes": len(indexes)}

    @app.put("/v1/indexes/{key}", status_code=204)
    def put_index(key: str, body: IndexBody, authorization: str = Header(default="")):
        check(key, authorization)
        with lock:  # one model, one request at a time
            indexes[key] = app.state.pipeline.index([s.model_dump() for s in body.sections], key)
            indexes.move_to_end(key)
            while len(indexes) > limit:
                indexes.popitem(last=False)

    @app.post("/v1/indexes/{key}/rank")
    def rank(key: str, body: RankBody, authorization: str = Header(default="")):
        check(key, authorization)
        with lock:
            if key not in indexes:
                raise HTTPException(404, "Unknown index")
            indexes.move_to_end(key)
            results, sources = app.state.pipeline.rank_detail(indexes[key], body.query, body.k)
        return {
            "results": [{"id": identity, "score": score} for identity, score in results],
            "sources": sources,
        }

    return app


app = create_ranker_app()
