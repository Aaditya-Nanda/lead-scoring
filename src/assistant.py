"""AI Assistant for the Lead Scoring web app.

Answers questions using live non-PII website stats (counts, scores, call log)
and returns direct navigation links to pages, filters, or specific enquiries.
Stores conversation history and distills ended sessions into short key-point
notes so the next session can continue with context.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

import httpx

from src.llm import _call_chat_with_retry

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSISTANT_PATH = ROOT / "data" / "assistant_memory.json"
MAX_MESSAGES = 40
MAX_NOTES = 10

log = logging.getLogger("lead_scoring")
_LOCK = threading.Lock()
ENQ_ID_MENTION_RE = re.compile(r"\b(?:NEW|ROW|ENQ)-[A-Za-z0-9_-]{1,20}\b")


def get_memory_path() -> Path:
    env = os.environ.get("ASSISTANT_LOG_PATH", "").strip()
    return Path(env) if env else DEFAULT_ASSISTANT_PATH


def _read_unlocked(path: Path) -> dict:
    empty = {"messages": [], "notes": []}
    if not path.exists():
        return empty
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return empty
        data = json.loads(raw)
        if not isinstance(data, dict):
            return empty
        msgs = data.get("messages") if isinstance(data.get("messages"), list) else []
        notes = data.get("notes") if isinstance(data.get("notes"), list) else []
        return {"messages": msgs[-MAX_MESSAGES:], "notes": notes[-MAX_NOTES:]}
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("could not read assistant memory %s (%s); treating as empty", path, exc)
        return empty


def _write_unlocked(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "messages": data.get("messages", [])[-MAX_MESSAGES:],
            "notes": data.get("notes", [])[-MAX_NOTES:],
        },
        indent=2,
    )
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".assistant_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def get_assistant_state() -> dict:
    path = get_memory_path()
    with _LOCK:
        return _read_unlocked(path)


def _suggest_links(query: str, reply: str, snapshot: dict) -> list[dict]:
    """Build direct clickable app links relevant to the user's query and reply."""
    links: list[dict] = []
    seen: set[str] = set()

    def add(label: str, target: str) -> None:
        if target not in seen:
            seen.add(target)
            links.append({"label": label, "target": target})

    combined = f"{query} {reply}".lower()
    valid_ids = {r["enquiry_id"] for r in snapshot.get("top_uncalled", []) + snapshot.get("top_all", [])}
    for eid in ENQ_ID_MENTION_RE.findall(f"{query} {reply}"):
        if not valid_ids or eid in valid_ids:
            add(f"Open {eid}", f"enquiry:{eid}")

    if any(k in combined for k in ("first", "top", "best", "priority", "whom", "who should")):
        top_uncalled = snapshot.get("top_uncalled") or []
        if top_uncalled:
            first_id = top_uncalled[0]["enquiry_id"]
            add(f"Open top lead ({first_id})", f"enquiry:{first_id}")
        add("Filter: Call today", "filter:call_today")

    if any(k in combined for k in ("left", "remaining", "not called", "uncalled")):
        add("Filter: Not called", "filter:not_called")

    if any(k in combined for k in ("joined", "agreed", "converted")):
        add("Filter: Joined", "filter:joined")

    if any(k in combined for k in ("insight", "accuracy", "auc", "precision", "recall", "model", "calibration")):
        add("Open Model insights", "view:insights")

    if not links:
        add("Go to Call list", "view:list")
    return links[:4]


def chat_assistant(query: str, snapshot: dict, client: httpx.Client | None = None) -> dict:
    clean_q = query.strip()
    if not clean_q:
        raise ValueError("Query cannot be empty")

    path = get_memory_path()
    with _LOCK:
        state = _read_unlocked(path)
        history = list(state["messages"])
        notes = list(state["notes"])

    recent_notes = [f"- ({n.get('date', '')}) {n.get('summary', '')}" for n in notes[-3:]]
    sys_prompt = (
        "You are the concise Lead Scoring web-app assistant for coaching-institute counsellors.\n"
        "Answer directly in 1-2 short sentences using ONLY the live website stats and remembered notes below. "
        "Do not show reasoning or analysis.\n"
        "Never invent numbers or names. Refer to leads by enquiry_id (e.g. NEW-00042).\n"
        f"Live website stats: {json.dumps(snapshot)}\n"
        + ("Remembered notes from previous sessions:\n" + "\n".join(recent_notes) if recent_notes else "")
    )

    chat_msgs = [{"role": "system", "content": sys_prompt}]
    for m in history[-6:]:
        role = "user" if m.get("role") == "user" else "assistant"
        chat_msgs.append({"role": role, "content": m.get("text", "")})
    chat_msgs.append({"role": "user", "content": clean_q})

    text, tokens, cost, err = _call_chat_with_retry(chat_msgs, client=client, max_tokens=1400)
    if err or not text:
        # Helpful deterministic fallback using live stats if provider fails
        uncalled = snapshot.get("left_to_call", 0)
        joined = snapshot.get("joined", 0)
        top = (snapshot.get("top_uncalled") or [{}])[0]
        top_txt = f" Top uncalled lead: {top['enquiry_id']} (score {top['score']})." if top.get("enquiry_id") else ""
        text = f"There are {uncalled} enquiries left to call and {joined} joined.{top_txt}"

    links = _suggest_links(clean_q, text, snapshot)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    user_msg = {"role": "user", "text": clean_q, "timestamp": now}
    bot_msg = {"role": "assistant", "text": text, "links": links, "tokens": tokens, "cost_usd": cost, "timestamp": now}

    with _LOCK:
        cur = _read_unlocked(path)
        cur["messages"].extend([user_msg, bot_msg])
        _write_unlocked(path, cur)
        updated = _read_unlocked(path)

    return {"reply": bot_msg, **updated}


def end_assistant_session(client: httpx.Client | None = None) -> dict:
    """Summarize active conversation into short key-point notes and start a clean session."""
    path = get_memory_path()
    with _LOCK:
        state = _read_unlocked(path)
        msgs = list(state["messages"])

    if not msgs:
        return {"note": None, **state}

    transcript = "\n".join(f"{m.get('role', 'user')}: {m.get('text', '')}" for m in msgs[-16:])
    summary_text, _, _, err = _call_chat_with_retry(
        [
            {
                "role": "system",
                "content": "Summarize this counsellor assistant chat into 2-3 ultra-short bullet key points (max 45 words total) so the counsellor remembers what they discussed tomorrow.",
            },
            {"role": "user", "content": transcript},
        ],
        client=client,
    )
    if err or not summary_text:
        user_qs = [m["text"] for m in msgs if m.get("role") == "user"]
        summary_text = "Asked about: " + "; ".join(user_qs[:3])[:180]

    now = datetime.now(timezone.utc)
    note = {
        "date": now.date().isoformat(),
        "summary": summary_text.strip(),
        "created_at": now.isoformat(timespec="seconds"),
    }
    with _LOCK:
        cur = _read_unlocked(path)
        cur["notes"].append(note)
        cur["messages"] = []
        _write_unlocked(path, cur)
        updated = _read_unlocked(path)

    return {"note": note, **updated}
