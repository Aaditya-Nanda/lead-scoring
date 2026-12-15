"""FastAPI app.

Endpoints
  GET  /                 simple screen: enquiries sorted by score (bonus)
  GET  /health           is the model loaded? is the LLM enabled?
  POST /score            score ONE enquiry -> score, top-3 reasons, next action
  POST /score/batch      score up to 500 enquiries, returned sorted by score
  POST /score/csv        score a whole CSV file; bad rows reported, not fatal
  GET  /api/enquiries    the sample "new enquiries" file, scored and sorted
  GET  /api/model        metrics + evaluation results (Model insights screen)

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import io
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.assistant import chat_assistant, end_assistant_session, get_assistant_state
from src.call_log import (
    MAX_NOTE_LEN,
    CallOutcome,
    export_calls_csv,
    get_calls_state,
    record_call,
    undo_latest_call,
    validate_enquiry_id,
)
from src.llm import (
    clear_runtime_config,
    draft_message,
    fetch_provider_models,
    get_llm_status,
    llm_enabled,
    rewrite_message,
    set_runtime_config,
    template_message,
)
from src.schema import ALIASES, COURSES, LOCATIONS, MAX_FOLLOW_UPS, MAX_RESPONSE_TIME_HOURS, SOURCES
from src.scorer import LeadScorer, ScoringError

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("lead_scoring")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

STATE: dict = {"scorer": None, "load_error": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        STATE["scorer"] = LeadScorer()
        log.info("model %s loaded", STATE["scorer"].model_version)
    except Exception as exc:  # the API still starts, /score returns 503
        STATE["load_error"] = f"{type(exc).__name__}: {exc}"
        log.error("could not load model: %s (run `python -m src.train`)", exc)
    yield


app = FastAPI(
    title="Lead Scoring API",
    description="Scores coaching-institute enquiries 0-100 so counsellors call the most promising ones first.",
    version="1.0.0",
    lifespan=lifespan,
)


def _normalise(value: str, field: str, allowed: list[str]) -> str:
    v = value.strip()
    for a in allowed:
        if v.lower() == a.lower():
            return a
    if v.lower() in ALIASES[field]:
        return ALIASES[field][v.lower()]
    raise ValueError(f"unknown {field} '{value}'. Allowed: {allowed}")


class Enquiry(BaseModel):
    # extra="forbid": a typo like "folow_ups" is an error, not silently ignored
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "enquiry_id": "ENQ-1001",
                "course": "NEET",
                "source": "Referral",
                "response_time_hours": 1.5,
                "num_follow_ups": 2,
                "location": "Local (<5 km)",
                "attended_demo": True,
                "asked_about_fees": True,
            }
        },
    )

    enquiry_id: str | None = Field(default=None, max_length=40)
    course: str = Field(description=f"One of {COURSES} (aliases like 'neet', 'iit' accepted)")
    source: str = Field(description=f"One of {SOURCES} (aliases like 'insta', 'walkin' accepted)")
    response_time_hours: float = Field(ge=0, le=MAX_RESPONSE_TIME_HOURS, allow_inf_nan=False,
                                       description="Hours until we first replied. 0 for walk-ins.")
    num_follow_ups: int = Field(ge=0, le=MAX_FOLLOW_UPS)
    location: str = Field(description=f"One of {LOCATIONS}")
    attended_demo: bool = False
    asked_about_fees: bool = False

    @field_validator("course")
    @classmethod
    def _course(cls, v: str) -> str:
        return _normalise(v, "course", COURSES)

    @field_validator("source")
    @classmethod
    def _source(cls, v: str) -> str:
        return _normalise(v, "source", SOURCES)

    @field_validator("location")
    @classmethod
    def _location(cls, v: str) -> str:
        return _normalise(v, "location", LOCATIONS)


class Reason(BaseModel):
    field: str
    value: str | float | int | bool
    direction: Literal["raises", "lowers"]
    impact_points: int = Field(description="Approx. change in score vs an average enquiry")
    text: str


class NextAction(BaseModel):
    code: Literal["call_today", "send_fee_details", "follow_up_in_3_days", "move_to_nurture"]
    label: str
    detail: str


class Message(BaseModel):
    text: str
    source: Literal["llm", "template"]
    rejected_reason: str | None
    cost_usd: float
    tokens: dict[str, int]


class ScoreResult(BaseModel):
    enquiry_id: str | None
    score: int = Field(ge=0, le=100)
    band: Literal["High", "Medium", "Low"]
    likely_to_join: bool
    reasons: list[Reason] = Field(min_length=1, max_length=3)
    next_action: NextAction
    confidence: Literal["normal", "low"]
    warnings: list[str]
    model_version: str
    message: Message | None = None
    latency_ms: float


def _scorer() -> LeadScorer:
    if STATE["scorer"] is None:
        raise HTTPException(503, f"Model not loaded: {STATE['load_error']}. Run `python -m src.train`.")
    return STATE["scorer"]


def _score_one(enq: Enquiry, include_message: bool, quiet: bool = False) -> ScoreResult:
    t0 = time.perf_counter()
    data = enq.model_dump()
    try:
        out = _scorer().score(data)
    except ScoringError as exc:
        log.error("scoring failed for %s: %s", enq.enquiry_id, exc)
        raise HTTPException(500, f"Scoring failed a safety check: {exc}")
    if include_message:
        out["message"] = draft_message(data, out["next_action"]["code"])
    out["enquiry_id"] = enq.enquiry_id
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    # ScoreResult(...) re-validates the output: a score of 140 or 4 reasons would raise here
    result = ScoreResult(**out)
    (log.debug if quiet else log.info)(
        "scored id=%s score=%d action=%s", enq.enquiry_id, result.score, result.next_action.code
    )
    return result


def _score_table(df: pd.DataFrame, id_prefix: str) -> dict:
    """Score every row of a table. Bad rows are reported, not fatal."""
    rows, errors = [], []
    df = df.rename(columns=lambda c: str(c).strip())
    has_enquiry_id = "enquiry_id" in df.columns
    for i, rec in enumerate(df.to_dict(orient="records"), start=1):
        # empty cells -> "not given", so defaults / "field required" apply
        clean = {k: v for k, v in rec.items() if not (isinstance(v, float) and v != v) and v != ""}
        fields = {k: clean[k] for k in Enquiry.model_fields if k in clean}
        fields.setdefault("enquiry_id", f"{id_prefix}-{i:04d}")
        fields["enquiry_id"] = str(fields["enquiry_id"])[:40]
        try:
            enq = Enquiry(**fields)
        except ValidationError as exc:
            msgs = [f"{'.'.join(map(str, e['loc'])) or 'row'}: {e['msg'].removeprefix('Value error, ')}" for e in exc.errors()]
            errors.append({"row": i, "enquiry_id": fields["enquiry_id"], "errors": msgs})
            continue
        r = _score_one(enq, include_message=False, quiet=True)
        rows.append({**enq.model_dump(), "enquiry_date": clean.get("enquiry_date"), **r.model_dump()})
    rows.sort(key=lambda r: -r["score"])
    log.info("scored table: %d ok, %d rejected", len(rows), len(errors))
    return {
        "total": len(df),
        "scored": len(rows),
        "rejected": len(errors),
        "has_enquiry_id": has_enquiry_id,
        "rows": rows,
        "errors": errors,
    }


@app.get("/health", tags=["Info"])
def health() -> dict:
    s = STATE["scorer"]
    return {
        "status": "ok" if s else "model_not_loaded",
        "model_version": s.model_version if s else None,
        "trained_at": s.trained_at if s else None,
        "llm_enabled": llm_enabled(),
    }


@app.post("/score", response_model=ScoreResult, tags=["Scoring"], summary="Score one enquiry")
def score(enquiry: Enquiry, include_message: bool = Query(False, description="Also draft a WhatsApp message")):
    return _score_one(enquiry, include_message)


@app.post("/score/batch", response_model=list[ScoreResult], tags=["Scoring"], summary="Score up to 500 enquiries (JSON)")
def score_batch(enquiries: list[Enquiry]):
    if len(enquiries) > 500:
        raise HTTPException(413, "At most 500 enquiries per batch.")
    results = [_score_one(e, include_message=False, quiet=True) for e in enquiries]
    return sorted(results, key=lambda r: -r.score)


MAX_CSV_BYTES = 2_000_000
MAX_CSV_ROWS = 5000


@app.post(
    "/score/csv",
    tags=["Scoring"],
    summary="Score a CSV file of enquiries",
    description=(
        "Send the raw CSV as the request body (Content-Type: text/csv). Columns: course, source, "
        "response_time_hours, num_follow_ups, location, and optionally enquiry_id, enquiry_date, "
        "attended_demo, asked_about_fees. Other columns are ignored. Bad rows are listed in `errors` "
        "and the rest are still scored."
    ),
    openapi_extra={"requestBody": {"content": {"text/csv": {"schema": {"type": "string"}}}, "required": True}},
)
async def score_csv(request: Request) -> dict:
    raw = await request.body()
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(413, f"CSV too large (max {MAX_CSV_BYTES // 1_000_000} MB).")
    try:
        text = raw.decode("utf-8-sig")
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise HTTPException(400, f"Could not read CSV: {exc}")
    if df.empty:
        raise HTTPException(400, "CSV has no data rows.")
    if len(df) > MAX_CSV_ROWS:
        raise HTTPException(413, f"At most {MAX_CSV_ROWS} rows per file.")
    required = {"course", "source", "response_time_hours", "num_follow_ups", "location"}
    missing = required - {c.strip() for c in df.columns}
    if missing:
        raise HTTPException(400, f"CSV is missing column(s): {', '.join(sorted(missing))}")
    return _score_table(df, "ROW")


@app.get("/api/enquiries", tags=["Screen"], summary="Sample enquiries, scored and sorted")
def list_enquiries() -> dict:
    df = pd.read_csv(ROOT / "data" / "new_enquiries.csv", dtype=str, keep_default_na=False)
    return _score_table(df, "NEW")


@app.get("/api/model", tags=["Info"], summary="Model metrics and evaluation results")
def model_info() -> dict:
    """Training metrics + evaluation results, for the Model insights screen."""
    def load(name: str):
        p = ROOT / "reports" / name
        return json.loads(p.read_text()) if p.exists() else None

    return {"health": health(), "metrics": load("metrics.json"), "evaluation": load("evaluation_results.json")}


class CallLogInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enquiry_id: str = Field(min_length=1, max_length=40)
    outcome: CallOutcome
    note: str | None = Field(default=None, max_length=MAX_NOTE_LEN)

    @field_validator("enquiry_id")
    @classmethod
    def _eid(cls, v: str) -> str:
        return validate_enquiry_id(v)


def _current_band_by_id() -> dict[str, str]:
    if STATE["scorer"] is None:
        return {}
    path = ROOT / "data" / "new_enquiries.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    scored = _score_table(df, "NEW")
    return {r["enquiry_id"]: r["band"] for r in scored["rows"] if r.get("enquiry_id")}


@app.post("/api/calls", tags=["Calls"], summary="Log a call outcome for an enquiry")
def post_call(payload: CallLogInput) -> dict:
    entry = record_call(payload.enquiry_id, payload.outcome, payload.note)
    return {"entry": entry, **get_calls_state(_current_band_by_id())}


@app.get("/api/calls", tags=["Calls"], summary="Latest call outcomes and summary by outcome and band")
def get_calls() -> dict:
    return get_calls_state(_current_band_by_id())


@app.get("/api/calls/export", tags=["Calls"], summary="Export call log as CSV")
def export_calls() -> Response:
    return Response(
        content=export_calls_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=call_log.csv"},
    )


@app.delete("/api/calls/{enquiry_id}", tags=["Calls"], summary="Undo latest call outcome for an enquiry")
def delete_call(enquiry_id: str) -> dict:
    try:
        eid = validate_enquiry_id(enquiry_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    res = undo_latest_call(eid)
    return {**res, **get_calls_state(_current_band_by_id())}


class LLMConfigInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str | None = Field(default=None, max_length=300)
    base_url: str | None = Field(default=None, max_length=300)
    model: str | None = Field(default=None, max_length=120)
    verify: bool = True


@app.get("/api/llm/status", tags=["AI"], summary="Current LLM status (never exposes API key)")
def llm_status() -> dict:
    return get_llm_status()


@app.post("/api/llm/config", tags=["AI"], summary="Verify and set an in-memory LLM API key for this server session")
def llm_config(payload: LLMConfigInput) -> dict:
    try:
        return set_runtime_config(payload.api_key, payload.base_url, payload.model, verify=payload.verify)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.delete("/api/llm/config", tags=["AI"], summary="Clear the in-memory LLM API key")
def llm_config_clear() -> dict:
    return clear_runtime_config()


class LLMModelsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str | None = Field(default=None, max_length=300)
    base_url: str | None = Field(default=None, max_length=300)


@app.post("/api/llm/models", tags=["AI"], summary="List available models from the selected provider")
def llm_models(payload: LLMModelsInput) -> dict:
    try:
        return {"models": fetch_provider_models(payload.api_key, payload.base_url)}
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Could not load models: {type(exc).__name__}")


class MessageDefaultInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course: str
    attended_demo: bool = False
    next_action: Literal["call_today", "send_fee_details", "follow_up_in_3_days", "move_to_nurture"]

    @field_validator("course")
    @classmethod
    def _course(cls, v: str) -> str:
        return _normalise(v, "course", COURSES)


class MessageRewriteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course: str
    source: str
    attended_demo: bool = False
    asked_about_fees: bool = False
    next_action: Literal["call_today", "send_fee_details", "follow_up_in_3_days", "move_to_nurture"]
    current_text: str = Field(default="", max_length=1000)
    instruction: str = Field(min_length=1, max_length=300)

    @field_validator("course")
    @classmethod
    def _course(cls, v: str) -> str:
        return _normalise(v, "course", COURSES)

    @field_validator("source")
    @classmethod
    def _source(cls, v: str) -> str:
        return _normalise(v, "source", SOURCES)


@app.post("/api/message/default", response_model=Message, tags=["AI"], summary="Return the default safe template message")
def message_default(payload: MessageDefaultInput) -> dict:
    return {
        "text": template_message({"course": payload.course, "attended_demo": payload.attended_demo}, payload.next_action),
        "source": "template",
        "rejected_reason": None,
        "cost_usd": 0.0,
        "tokens": {"input": 0, "output": 0},
    }


@app.post("/api/message/rewrite", response_model=Message, tags=["AI"], summary="Ask AI to revise the current message")
def message_rewrite(payload: MessageRewriteInput) -> dict:
    return rewrite_message(
        {
            "course": payload.course,
            "source": payload.source,
            "attended_demo": payload.attended_demo,
            "asked_about_fees": payload.asked_about_fees,
        },
        payload.next_action,
        payload.current_text,
        payload.instruction,
    )


class AssistantChatInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=500)


def _live_site_snapshot() -> dict:
    calls = get_calls_state(_current_band_by_id())
    latest = calls["latest"]
    summary = calls["summary"]
    rows = []
    if STATE["scorer"] is not None:
        path = ROOT / "data" / "new_enquiries.csv"
        if path.exists():
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            rows = _score_table(df, "NEW")["rows"]

    bands = {"High": 0, "Medium": 0, "Low": 0}
    top_all, top_uncalled = [], []
    for r in rows:
        bands[r["band"]] = bands.get(r["band"], 0) + 1
        item = {
            "enquiry_id": r["enquiry_id"],
            "score": r["score"],
            "band": r["band"],
            "course": r["course"],
            "source": r["source"],
            "next_action": r["next_action"]["code"],
            "status": latest.get(r["enquiry_id"], {}).get("outcome", "not_called"),
        }
        if len(top_all) < 5:
            top_all.append(item)
        if item["status"] == "not_called" and len(top_uncalled) < 5:
            top_uncalled.append(item)

    total = len(rows)
    called = summary["total_called"]
    return {
        "total_enquiries": total,
        "called": called,
        "left_to_call": max(0, total - called),
        "joined": summary["counts"]["joined"],
        "not_interested": summary["counts"]["not_interested"],
        "call_back_later": summary["counts"]["call_back_later"],
        "not_reached": summary["counts"]["not_reached"],
        "bands": bands,
        "by_band_calls": summary["by_band"],
        "top_uncalled": top_uncalled,
        "top_all": top_all,
    }


@app.get("/api/assistant/state", tags=["AI"], summary="Get stored assistant conversation and previous session notes")
def assistant_state() -> dict:
    return get_assistant_state()


@app.post("/api/assistant/chat", tags=["AI"], summary="Ask the AI assistant a question about live website state")
def assistant_chat(payload: AssistantChatInput) -> dict:
    if not llm_enabled():
        raise HTTPException(400, "Add an AI API key first to use the assistant.")
    try:
        return chat_assistant(payload.query, _live_site_snapshot())
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.post("/api/assistant/end-session", tags=["AI"], summary="Summarize session into key-point notes and clear active chat")
def assistant_end_session() -> dict:
    return end_assistant_session()


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(ROOT / "app" / "static" / "index.html")
