"""Day 9. FastAPI demo of the final NovaRec system (stage C, as of T2).

Run (from the repo root, Windows):  .venv\\Scripts\\python.exe -m uvicorn novarec.serve.api:app
then open http://127.0.0.1:8000/docs. (No --reload: it would load the files twice.)

Plain words
-----------
* endpoint = one URL the server answers, e.g. /recommend.
* lifespan = code FastAPI runs once when the server starts (and once when it stops). The
  Pipeline (all serving files, about 400 MB) is loaded there, so a request never reloads it.
* response model = a pydantic class that fixes the shape of the JSON answer; /docs shows it.
* status codes: 200 OK, 404 unknown id, 422 bad parameter (e.g. k=0), 503 files not loaded.
"""
from __future__ import annotations

import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from novarec.config import ROOT

from .pipeline import K_MAX, K_MIN, Pipeline, UnknownItemError, UnknownUserError

log = logging.getLogger("novarec.api")
ENV_DIR = "NOVAREC_SERVING_DIR"
DEFAULT_DIR = ROOT / "artifacts" / "serving"
HOW_TO = (f"Download serving_bundle.zip (made by notebooks/09_export_serving.ipynb) and unzip it "
          f"into artifacts/ so that artifacts/serving/settings.json exists, or set {ENV_DIR} to "
          f"the folder that holds the serving files. Then restart the server.")


def serving_dir() -> Path:
    return Path(os.environ.get(ENV_DIR) or DEFAULT_DIR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    d = serving_dir()
    app.state.serving_dir, app.state.pipe, app.state.load_error = str(d), None, None
    try:
        app.state.pipe = Pipeline(d)
        log.info("Serving files loaded from %s", d)
    except Exception as e:  # the app still starts; /health and /info keep working
        log.exception("Could not load serving files from %s", d)
        app.state.load_error = f"Serving files not loaded from {d}: {e} {HOW_TO}"
    yield
    app.state.pipe = None


app = FastAPI(title="NovaRec demo", lifespan=lifespan,
              description="Cold-start-aware recommendations for Amazon Sports & Outdoors: "
                          "Two-Tower retrieval -> XGBoost ranking -> MMR re-ranking, as of T2. "
                          "Try /demo_users first, then /history and /recommend for one user.")


def get_pipe(request: Request) -> Pipeline:
    """The loaded Pipeline, or 503 with a message that says how to get the files."""
    pipe = getattr(request.app.state, "pipe", None)
    if pipe is None:
        msg = getattr(request.app.state, "load_error", None) or f"Serving files not loaded. {HOW_TO}"
        raise HTTPException(status_code=503, detail=msg)
    return pipe


PIPE = Depends(get_pipe)   # 'give this endpoint the loaded Pipeline, or answer 503'


# ---------------------------------------------------------------------- clean values for JSON
def _text(x) -> str | None:
    """None for a missing or empty text (None, NaN, ""), else the text."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    s = str(x)
    return s if s.strip() else None


def _num(x) -> float | None:
    """A plain Python float, or None for NaN / infinity (they are not valid JSON)."""
    if x is None:
        return None
    f = float(x)
    return f if math.isfinite(f) else None


# ---------------------------------------------------------------------- response models
class Health(BaseModel):
    status: str


class Info(BaseModel):
    loaded: bool = Field(description="True when the serving files were loaded at startup.")
    serving_dir: str
    message: str | None = Field(None, description="Why the files are not loaded, and what to do.")
    catalog_size: int | None = Field(None, description="Items that can be recommended.")
    n_users: int | None = Field(None, description="Users with a user vector (known users).")
    t2_unix: float | None = Field(None, description="Cutoff T2 as a Unix time in seconds.")
    t2_date: str | None = Field(None, description="Cutoff T2 as a UTC date and time.")
    mmr_lambda: float | None = Field(None, description="MMR weight on relevance (1 = no "
                                                         "diversity).")
    use_rules: bool | None = Field(None, description="Whether category/cold rules run after MMR.")
    k_retrieval: int | None = Field(None, description="Candidates retrieved before ranking.")


class DemoUsers(BaseModel):
    users: list[str]


class HistoryItem(BaseModel):
    item_id: str
    title: str | None
    category: str | None


class History(BaseModel):
    user_id: str
    total: int = Field(description="How many liked items this user has before T2.")
    items: list[HistoryItem]


class RecItem(BaseModel):
    position: int = Field(description="1 = top of the list.")
    item_id: str
    title: str | None
    category: str | None
    is_cold: bool = Field(description="True if the item first appeared at or after T2.")
    tt_score: float | None = Field(description="Two-Tower retrieval score (dot product).")
    ranker_score: float | None = Field(description="XGBoost ranker score (higher = better).")


class Timings(BaseModel):
    retrieval: float
    rank: float
    rerank: float
    total: float


class Recommendation(BaseModel):
    user_id: str
    k: int
    items: list[RecItem]
    timings_ms: Timings


class SimilarItem(BaseModel):
    item_id: str
    title: str | None
    category: str | None
    is_cold: bool
    score: float | None = Field(description="Cosine of the two item-tower vectors (-1 to 1).")


class Similar(BaseModel):
    item_id: str
    title: str | None
    k: int
    items: list[SimilarItem]


def _not_found(e: KeyError) -> HTTPException:
    return HTTPException(status_code=404, detail=str(e))


K = Query(10, ge=K_MIN, le=K_MAX, description=f"How many items, {K_MIN} to {K_MAX}.")


# ---------------------------------------------------------------------- endpoints
@app.get("/health", response_model=Health, summary="Is the server up?",
         description="Always answers {\"status\": \"ok\"} while the server runs, even if the "
                     "serving files are missing.")
def health():
    return {"status": "ok"}


@app.get("/info", response_model=Info, summary="What is loaded",
         description="Catalog size, number of known users, the cutoff T2, and the re-ranking "
                     "settings. Answers even when the files are missing (loaded=false), with a "
                     "message that says how to get them.")
def info(request: Request):
    st = request.app.state
    pipe = getattr(st, "pipe", None)
    d = getattr(st, "serving_dir", str(serving_dir()))
    if pipe is None:
        return Info(loaded=False, serving_dir=d,
                    message=getattr(st, "load_error", None) or f"Serving files not loaded. {HOW_TO}")
    t2 = _num(pipe.settings.get("T2"))
    date = (datetime.fromtimestamp(t2, tz=timezone.utc).isoformat() if t2 is not None else None)
    return Info(loaded=True, serving_dir=d, catalog_size=len(pipe.catalog_idx),
                n_users=len(pipe.user_row), t2_unix=t2, t2_date=date, mmr_lambda=pipe.lam,
                use_rules=pipe.use_rules, k_retrieval=pipe.k_ret)


@app.get("/demo_users", response_model=DemoUsers, summary="User ids to try",
         description="A few known user ids, taken from the parity users in the serving folder "
                     "(test users whose top 10 was checked against the frozen Day 8 result).")
def demo_users(n: int = Query(5, ge=1, le=50, description="How many ids, 1 to 50."),
               pipe: Pipeline = PIPE):
    return DemoUsers(users=pipe.parity_users[:n])


@app.get("/history", response_model=History, summary="What this user liked before T2",
         description="Items this user rated 4 or 5 before T2 (one row per item), with title and "
                     "category. NOT in time order: they come in the order of the original data. "
                     "`total` is the full count; `limit` only shortens the list.")
def history(user_id: str = Query(description="A known user id, e.g. from /demo_users."),
            limit: int = Query(10, ge=1, le=50, description="How many items, 1 to 50."),
            pipe: Pipeline = PIPE):
    try:
        rows, total = pipe.history(user_id, limit)
    except UnknownUserError as e:
        raise _not_found(e) from None
    items = [HistoryItem(item_id=str(pipe.item_ids[i]), title=_text(pipe.titles[i]),
                         category=_text(pipe.leaf_names[i])) for i in rows.tolist()]
    return History(user_id=user_id, total=total, items=items)


@app.get("/recommend", response_model=Recommendation, summary="Top-k recommendations",
         description="Runs the full pipeline for one known user: Two-Tower retrieves 100 unseen "
                     "items, XGBoost scores them, MMR re-ranks for variety. Items the user "
                     "already saw are never shown. Timings are in milliseconds.")
def recommend(user_id: str = Query(description="A known user id, e.g. from /demo_users."),
              k: int = K, pipe: Pipeline = PIPE):
    try:
        r = pipe.recommend(user_id, k)
    except UnknownUserError as e:
        raise _not_found(e) from None
    items = [RecItem(position=p, item_id=str(it["item_id"]), title=_text(it["title"]),
                     category=_text(it["category"]), is_cold=bool(it["is_cold"]),
                     tt_score=_num(it["tt_score"]), ranker_score=_num(it["ranker_score"]))
             for p, it in enumerate(r["items"], start=1)]
    t = {name: float(v) for name, v in r["timings_ms"].items()}
    return Recommendation(user_id=user_id, k=r["k"], items=items, timings_ms=Timings(**t))


@app.get("/similar", response_model=Similar, summary="Items similar to one item",
         description="Nearest catalog items by the Two-Tower item vector. The score is MODEL "
                     "similarity (items that the same kind of users like), not text similarity "
                     "of titles. The item itself is never in the list.")
def similar(item_id: str = Query(description="An item id (parent_asin), e.g. from /recommend."),
            k: int = K, pipe: Pipeline = PIPE):
    try:
        rows, scores = pipe.similar(item_id, k)
    except UnknownItemError as e:
        raise _not_found(e) from None
    items = [SimilarItem(item_id=str(pipe.item_ids[i]), title=_text(pipe.titles[i]),
                         category=_text(pipe.leaf_names[i]), is_cold=bool(pipe.is_cold[i]),
                         score=_num(s)) for i, s in zip(rows.tolist(), scores.tolist())]
    me = pipe.item_row[str(item_id)]
    return Similar(item_id=str(item_id), title=_text(pipe.titles[me]), k=k, items=items)
