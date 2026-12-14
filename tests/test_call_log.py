"""Tests for call outcome logging. Uses a temp CALL_LOG_PATH, never data/call_log.json."""

from concurrent.futures import ThreadPoolExecutor
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.call_log import CallOutcome, record_call


@pytest.fixture()
def call_client(tmp_path, monkeypatch):
    monkeypatch.setenv("CALL_LOG_PATH", str(tmp_path / "call_log.json"))
    with TestClient(app) as c:
        yield c


def test_save_latest_wins_and_undo(call_client):
    r1 = call_client.post("/api/calls", json={"enquiry_id": "NEW-0001", "outcome": "not_reached", "note": "No answer"})
    assert r1.status_code == 200
    assert r1.json()["summary"]["total_called"] == 1
    assert r1.json()["latest"]["NEW-0001"]["outcome"] == "not_reached"

    # Latest entry wins
    r2 = call_client.post("/api/calls", json={"enquiry_id": "NEW-0001", "outcome": "joined", "note": "Paid fee"})
    assert r2.status_code == 200
    assert r2.json()["summary"]["total_called"] == 1
    assert r2.json()["summary"]["counts"]["joined"] == 1
    assert r2.json()["summary"]["counts"]["not_reached"] == 0
    assert r2.json()["latest"]["NEW-0001"]["outcome"] == "joined"

    # Undo restores previous entry
    u1 = call_client.delete("/api/calls/NEW-0001")
    assert u1.status_code == 200
    assert u1.json()["undone"] is True
    assert u1.json()["latest"]["NEW-0001"]["outcome"] == "not_reached"

    # Undo again removes last entry
    u2 = call_client.delete("/api/calls/NEW-0001")
    assert u2.status_code == 200
    assert u2.json()["undone"] is True
    assert "NEW-0001" not in u2.json()["latest"]
    assert u2.json()["summary"]["total_called"] == 0


def test_summary_math_per_band(call_client):
    rows = call_client.get("/api/enquiries").json()["rows"]
    high = [r["enquiry_id"] for r in rows if r["band"] == "High"]
    med = [r["enquiry_id"] for r in rows if r["band"] == "Medium"]
    assert len(high) >= 2 and len(med) >= 1

    call_client.post("/api/calls", json={"enquiry_id": high[0], "outcome": "joined"})
    call_client.post("/api/calls", json={"enquiry_id": high[1], "outcome": "not_interested"})
    call_client.post("/api/calls", json={"enquiry_id": med[0], "outcome": "call_back_later"})

    summary = call_client.get("/api/calls").json()["summary"]
    assert summary["total_called"] == 3
    assert summary["by_band"]["High"] == {"called": 2, "joined": 1, "join_rate": 0.5}
    assert summary["by_band"]["Medium"] == {"called": 1, "joined": 0, "join_rate": 0.0}
    assert "Low" not in summary["by_band"]  # bands with 0 calls are skipped


@pytest.mark.parametrize("payload", [
    {"enquiry_id": "", "outcome": "joined"},
    {"enquiry_id": "bad id with spaces", "outcome": "joined"},
    {"enquiry_id": "../secret", "outcome": "joined"},
    {"enquiry_id": "A" * 41, "outcome": "joined"},
    {"enquiry_id": "NEW-0001", "outcome": "invalid_outcome"},
    {"enquiry_id": "NEW-0001", "outcome": "joined", "note": "x" * 201},
    {"enquiry_id": "NEW-0001", "outcome": "joined", "extra": 1},
])
def test_validation_errors(call_client, payload):
    assert call_client.post("/api/calls", json=payload).status_code == 422


def test_delete_invalid_id_returns_422(call_client):
    assert call_client.delete("/api/calls/bad%20id").status_code == 422


def test_corrupt_file_handled_gracefully(tmp_path, monkeypatch):
    log_path = tmp_path / "call_log.json"
    log_path.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setenv("CALL_LOG_PATH", str(log_path))

    with TestClient(app) as c:
        g = c.get("/api/calls")
        assert g.status_code == 200
        assert g.json()["summary"]["total_called"] == 0

        p = c.post("/api/calls", json={"enquiry_id": "NEW-0001", "outcome": "joined"})
        assert p.status_code == 200
        assert p.json()["summary"]["total_called"] == 1


def test_concurrent_writes_do_not_corrupt_file(tmp_path, monkeypatch):
    log_path = tmp_path / "call_log.json"
    monkeypatch.setenv("CALL_LOG_PATH", str(log_path))

    def worker(i: int) -> None:
        record_call(f"ENQ-{i:04d}", CallOutcome.call_back_later, f"Note {i}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(24)))

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert len(data["history"]) == 24
    assert {e["enquiry_id"] for e in data["history"]} == {f"ENQ-{i:04d}" for i in range(24)}


def test_export_csv(call_client):
    call_client.post("/api/calls", json={"enquiry_id": "NEW-0001", "outcome": "joined", "note": "Confirmed"})
    r = call_client.get("/api/calls/export")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    lines = r.text.strip().splitlines()
    assert lines[0] == "enquiry_id,outcome,note,timestamp"
    assert "NEW-0001,joined,Confirmed," in lines[1]
