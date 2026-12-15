"""Tests for the floating AI assistant and persistent session key-point notes."""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.assistant import chat_assistant, end_assistant_session
from src.llm import clear_runtime_config, set_runtime_config


@pytest.fixture(autouse=True)
def isolated_assistant(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSISTANT_LOG_PATH", str(tmp_path / "assistant_memory.json"))
    monkeypatch.setenv("CALL_LOG_PATH", str(tmp_path / "call_log.json"))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    clear_runtime_config()
    yield
    clear_runtime_config()


def test_assistant_requires_api_key():
    with TestClient(app) as c:
        r = c.post("/api/assistant/chat", json={"query": "How many left to call?"})
        assert r.status_code == 400


def test_assistant_chat_links_persistence_and_end_session():
    set_runtime_config("test-key-9999-1234", "https://example.com/v1", "test-model")

    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "Call NEW-00042 first; 60 enquiries are left to call."}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 15},
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    snapshot = {
        "total_enquiries": 60,
        "called": 0,
        "left_to_call": 60,
        "joined": 0,
        "top_uncalled": [{"enquiry_id": "NEW-00042", "score": 88}],
        "top_all": [{"enquiry_id": "NEW-00042", "score": 88}],
    }
    res = chat_assistant("Whom should I call first and how many left?", snapshot, client=client)
    assert len(res["messages"]) == 2
    targets = {l["target"] for l in res["reply"]["links"]}
    assert "enquiry:NEW-00042" in targets
    assert "filter:not_called" in targets

    # End session -> distills key-point note and clears active messages
    ended = end_assistant_session(client=client)
    assert ended["messages"] == []
    assert len(ended["notes"]) == 1
    assert ended["note"]["summary"]

    with TestClient(app) as c:
        st = c.get("/api/assistant/state").json()
        assert st["messages"] == []
        assert len(st["notes"]) == 1


def test_assistant_corrupt_memory_handled_gracefully(tmp_path, monkeypatch):
    mem = tmp_path / "assistant_memory.json"
    mem.write_text("{corrupt", encoding="utf-8")
    monkeypatch.setenv("ASSISTANT_LOG_PATH", str(mem))
    with TestClient(app) as c:
        r = c.get("/api/assistant/state")
        assert r.status_code == 200
        assert r.json() == {"messages": [], "notes": []}
