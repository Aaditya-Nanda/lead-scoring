"""Unit tests. Run:  pytest -q"""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src import llm

GOOD = {
    "course": "NEET",
    "source": "Referral",
    "response_time_hours": 1.5,
    "num_follow_ups": 2,
    "location": "Local (<5 km)",
    "attended_demo": True,
    "asked_about_fees": True,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_score_shape(client):
    r = client.post("/score", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["score"] <= 100
    assert len(body["reasons"]) == 3
    assert body["next_action"]["code"] in {"call_today", "send_fee_details", "follow_up_in_3_days", "move_to_nurture"}


def test_better_lead_scores_higher(client):
    hot = client.post("/score", json=GOOD).json()["score"]
    cold = client.post("/score", json={**GOOD, "source": "Instagram", "location": "Other city (>50 km)",
                                       "attended_demo": False, "asked_about_fees": False,
                                       "response_time_hours": 72}).json()["score"]
    assert hot > cold + 30


def test_slower_reply_never_increases_score(client):
    scores = [client.post("/score", json={**GOOD, "response_time_hours": h}).json()["score"] for h in (0, 2, 12, 48, 120)]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("patch", [
    {"course": "MBA"},
    {"response_time_hours": -1},
    {"num_follow_ups": 999},
    {"num_follow_ups": "two"},
    {"unknown_field": 1},
])
def test_bad_input_rejected(client, patch):
    assert client.post("/score", json={**GOOD, **patch}).status_code == 422


def test_out_of_training_range_is_flagged(client):
    body = client.post("/score", json={**GOOD, "response_time_hours": 600}).json()
    assert body["confidence"] == "low" and body["warnings"]


def test_batch_sorted(client):
    batch = [GOOD, {**GOOD, "source": "Facebook", "attended_demo": False}]
    scores = [r["score"] for r in client.post("/score/batch", json=batch).json()]
    assert scores == sorted(scores, reverse=True)


def test_list_enquiries_sorted(client):
    body = client.get("/api/enquiries").json()
    rows = body["rows"]
    assert len(rows) > 0 and body["rejected"] == 0
    assert [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)


CSV = (
    "enquiry_id,course,source,response_time_hours,num_follow_ups,location,attended_demo,asked_about_fees,notes\n"
    "A1,NEET,walkin,0,2,local,yes,yes,keen\n"
    "A2,MBA,Referral,1,1,local,no,no,\n"          # unknown course
    "A3,JEE,insta,,1,local,no,no,\n"              # missing response time
    "A4,JEE,Instagram,30,0,Other city (>50 km),no,no,\n"
)


def test_csv_scores_good_rows_and_reports_bad_ones(client):
    r = client.post("/score/csv", content=CSV, headers={"Content-Type": "text/csv"})
    assert r.status_code == 200
    body = r.json()
    assert (body["total"], body["scored"], body["rejected"]) == (4, 2, 2)
    assert [e["enquiry_id"] for e in body["errors"]] == ["A2", "A3"]
    assert "Value error" not in body["errors"][0]["errors"][0]
    assert body["rows"][0]["enquiry_id"] == "A1"  # best first


@pytest.mark.parametrize("csv_text, status", [
    ("", 400),                                     # empty
    ("course,source\nNEET,Referral\n", 400),       # missing columns
])
def test_csv_bad_files(client, csv_text, status):
    assert client.post("/score/csv", content=csv_text, headers={"Content-Type": "text/csv"}).status_code == status


def test_model_info(client):
    body = client.get("/api/model").json()
    assert body["metrics"]["test"]["logistic_regression"]["precision"] > 0
    assert len(body["metrics"]["calibration_deciles_test"]) == 10


def test_no_demo_invite_after_demo(client):
    # a warm lead who already attended a demo must not be invited to another one
    from src.scorer import next_action
    from src.llm import template_message
    enq = {**GOOD, "attended_demo": True, "asked_about_fees": False}
    action = next_action(45, enq)  # a Medium score without a fee question -> follow up
    assert action["code"] == "follow_up_in_3_days"
    assert "demo-class invite" not in action["detail"]
    assert "attending the demo" in template_message(enq, action["code"])


# ---------- LLM safety: fake the provider so no key or network is needed ----------

def _fake_llm(reply: str) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"message": {"content": reply}}],
            "usage": {"prompt_tokens": 230, "completion_tokens": 60},
        })
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_llm_good_reply_used(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test")
    reply = "Hi! Thanks for your interest in our NEET programme. Would you like to attend a free demo class this week? Reply here and we will book a slot."
    out = llm.draft_message(GOOD, "follow_up_in_3_days", client=_fake_llm(reply))
    assert out["source"] == "llm" and out["cost_usd"] > 0


def test_llm_unsafe_reply_replaced_by_template(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test")
    reply = "Hi! Join now and we guarantee 100% selection in NEET. Pay Rs 40000 today at www.example.com to lock your seat."
    out = llm.draft_message(GOOD, "call_today", client=_fake_llm(reply))
    assert out["source"] == "template"
    assert "rejected" in out["rejected_reason"]


def test_llm_network_failure_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test")

    def boom(request):
        raise httpx.ConnectError("down")
    out = llm.draft_message(GOOD, "call_today", client=httpx.Client(transport=httpx.MockTransport(boom)))
    assert out["source"] == "template" and "failed" in out["rejected_reason"]


def test_llm_disabled_without_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert llm.draft_message(GOOD, "call_today")["source"] == "template"
