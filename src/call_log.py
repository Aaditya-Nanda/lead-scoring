"""File-backed call outcome log for counselling follow-ups.

Stores only non-PII fields: enquiry_id, outcome, optional note (<= 200 chars),
and UTC ISO-8601 timestamp. Outcomes are logged and displayed only; they never
modify model scores.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALL_LOG_PATH = ROOT / "data" / "call_log.json"
ENQUIRY_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")
MAX_NOTE_LEN = 200

log = logging.getLogger("lead_scoring")
_LOCK = threading.Lock()


class CallOutcome(str, Enum):
    joined = "joined"
    not_interested = "not_interested"
    call_back_later = "call_back_later"
    not_reached = "not_reached"


def get_log_path() -> Path:
    env = os.environ.get("CALL_LOG_PATH", "").strip()
    return Path(env) if env else DEFAULT_CALL_LOG_PATH


def validate_enquiry_id(enquiry_id: str) -> str:
    v = enquiry_id.strip()
    if not ENQUIRY_ID_RE.fullmatch(v):
        raise ValueError(
            "enquiry_id must be 1-40 characters of letters, digits, '_', '.', or '-'"
        )
    return v


def _read_unlocked(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return []
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("history"), list):
            log.warning("corrupt call log structure at %s; treating as empty", path)
            return []
        valid: list[dict] = []
        for item in data["history"]:
            if (
                isinstance(item, dict)
                and isinstance(item.get("enquiry_id"), str)
                and isinstance(item.get("outcome"), str)
                and item.get("outcome") in {o.value for o in CallOutcome}
            ):
                valid.append(item)
        return valid
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("could not read call log %s (%s); treating as empty", path, exc)
        return []


def _write_unlocked(path: Path, history: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"history": history}, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".call_log_", suffix=".tmp")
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


def _latest_map(history: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for entry in history:
        latest[entry["enquiry_id"]] = entry
    return latest


def record_call(enquiry_id: str, outcome: CallOutcome, note: str | None = None) -> dict:
    eid = validate_enquiry_id(enquiry_id)
    clean_note = note.strip() if note else None
    if clean_note == "":
        clean_note = None
    if clean_note and len(clean_note) > MAX_NOTE_LEN:
        raise ValueError(f"note must be at most {MAX_NOTE_LEN} characters")

    entry = {
        "enquiry_id": eid,
        "outcome": outcome.value,
        "note": clean_note,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = get_log_path()
    with _LOCK:
        history = _read_unlocked(path)
        history.append(entry)
        _write_unlocked(path, history)
    return entry


def undo_latest_call(enquiry_id: str) -> dict:
    eid = validate_enquiry_id(enquiry_id)
    path = get_log_path()
    with _LOCK:
        history = _read_unlocked(path)
        idx = None
        for i in range(len(history) - 1, -1, -1):
            if history[i]["enquiry_id"] == eid:
                idx = i
                break
        if idx is None:
            return {"enquiry_id": eid, "undone": False, "latest": None}
        history.pop(idx)
        _write_unlocked(path, history)
        latest = _latest_map(history).get(eid)
    return {"enquiry_id": eid, "undone": True, "latest": latest}


def get_calls_state(band_by_id: dict[str, str] | None = None) -> dict:
    path = get_log_path()
    with _LOCK:
        history = _read_unlocked(path)
    latest = _latest_map(history)
    counts = {o.value: 0 for o in CallOutcome}
    band_stats: dict[str, dict[str, int]] = {
        "High": {"called": 0, "joined": 0},
        "Medium": {"called": 0, "joined": 0},
        "Low": {"called": 0, "joined": 0},
    }
    bands = band_by_id or {}
    for eid, entry in latest.items():
        outcome = entry["outcome"]
        counts[outcome] += 1
        band = bands.get(eid)
        if band in band_stats:
            band_stats[band]["called"] += 1
            if outcome == CallOutcome.joined.value:
                band_stats[band]["joined"] += 1

    by_band = {
        band: {
            "called": s["called"],
            "joined": s["joined"],
            "join_rate": round(s["joined"] / s["called"], 3),
        }
        for band, s in band_stats.items()
        if s["called"] > 0
    }

    return {
        "latest": latest,
        "summary": {
            "total_called": len(latest),
            "counts": counts,
            "by_band": by_band,
        },
    }


def export_calls_csv() -> str:
    path = get_log_path()
    with _LOCK:
        history = _read_unlocked(path)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["enquiry_id", "outcome", "note", "timestamp"])
    for entry in history:
        writer.writerow([
            entry["enquiry_id"],
            entry["outcome"],
            entry.get("note") or "",
            entry["timestamp"],
        ])
    return buf.getvalue()
