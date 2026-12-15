"""Tests for in-memory LLM API key configuration endpoints."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.llm import clear_runtime_config


@pytest.fixture(autouse=True)
def reset_runtime_llm(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    clear_runtime_config()
    yield
    clear_runtime_config()


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_runtime_llm_config_lifecycle(client):
    s0 = client.get("/api/llm/status").json()
    assert s0["enabled"] is False
    assert s0["source"] == "none"

    fake_key = "test-runtime-key-12345"
    r = client.post("/api/llm/config", json={
        "api_key": fake_key,
        "base_url": "https://example.com/v1",
        "model": "test-model",
        "verify": False,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["enabled"] is True
    assert body["source"] == "runtime"
    assert body["base_url"] == "https://example.com/v1"
    assert body["model"] == "test-model"
    assert body["key_hint"] == "••••2345"
    assert fake_key not in str(body)  # never expose the key

    assert client.get("/health").json()["llm_enabled"] is True
    status_after = client.get("/api/llm/status").json()
    assert status_after["key_hint"] == "••••2345"
    assert fake_key not in str(status_after)

    d = client.delete("/api/llm/config")
    assert d.status_code == 200
    assert d.json()["enabled"] is False
    assert client.get("/health").json()["llm_enabled"] is False


@pytest.mark.parametrize("payload", [
    {"api_key": ""},
    {"api_key": "   "},
    {"api_key": "short", "verify": False},
    {"api_key": "gsk_has spaces_12345678", "verify": False},
    {"api_key": "sk-wrong-prefix-12345678", "base_url": "https://api.groq.com/openai/v1", "verify": False},
    {"api_key": "gsk_wrong_prefix_12345678", "base_url": "https://openrouter.ai/api/v1", "verify": False},
    {"api_key": "abc123456789012345", "base_url": "ftp://example.com", "verify": False},
    {"api_key": "abc123456789012345", "extra_field": 1},
])
def test_runtime_llm_config_validation(client, payload):
    r = client.post("/api/llm/config", json=payload)
    assert r.status_code == 422


def test_verify_llm_connection_rejects_bad_key_and_does_not_save():
    import httpx
    from src.llm import get_llm_status, set_runtime_config

    def fail_401(request):
        return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})

    client_401 = httpx.Client(transport=httpx.MockTransport(fail_401))
    with pytest.raises(ValueError, match="HTTP 401.*Invalid API Key"):
        set_runtime_config("gsk_invalid_123456789012", "https://api.groq.com/openai/v1", "llama-3.1-8b-instant", verify=True, client=client_401)
    assert get_llm_status()["enabled"] is False

    def ok_200(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    client_200 = httpx.Client(transport=httpx.MockTransport(ok_200))
    st = set_runtime_config("gsk_valid_12345678901234", "https://api.groq.com/openai/v1", "llama-3.1-8b-instant", verify=True, client=client_200)
    assert st["enabled"] is True


def test_message_default_and_rewrite_fallback(client):
    r_def = client.post("/api/message/default", json={
        "course": "NEET",
        "attended_demo": False,
        "next_action": "call_today",
    })
    assert r_def.status_code == 200
    assert r_def.json()["source"] == "template"
    assert "NEET" in r_def.json()["text"]

    # Without an API key, rewrite keeps the user's current text and explains why
    r_rew = client.post("/api/message/rewrite", json={
        "course": "NEET",
        "source": "Referral",
        "attended_demo": True,
        "asked_about_fees": False,
        "next_action": "call_today",
        "current_text": "Hi! Custom draft text here for our student.",
        "instruction": "Make it shorter",
    })
    assert r_rew.status_code == 200
    body = r_rew.json()
    assert body["text"] == "Hi! Custom draft text here for our student."
    assert body["source"] == "template"
    assert "LLM disabled" in body["rejected_reason"]


def test_message_rewrite_with_mocked_llm(monkeypatch):
    import httpx
    from src.llm import rewrite_message, set_runtime_config

    set_runtime_config("test-key-1234-5678", "https://example.com/v1", "test-model")
    mock_reply = "Hi! Thanks for attending our NEET demo class. Would you like to join this week's batch?"

    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": mock_reply}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 20},
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = rewrite_message(
        {"course": "NEET", "source": "Referral", "attended_demo": True, "asked_about_fees": False},
        "call_today",
        "Original message",
        "Mention this week's batch",
        client=client,
    )
    assert res["source"] == "llm"
    assert res["text"] == mock_reply
    assert res["tokens"] == {"input": 120, "output": 20}


def test_fetch_provider_models_tags_free_and_paid():
    import httpx
    from src.llm import fetch_provider_models

    def handler(request):
        return httpx.Response(200, json={
            "data": [
                {"id": "openai/gpt-4o-mini", "pricing": {"prompt": "0.00015", "completion": "0.0006"}},
                {"id": "meta-llama/llama-3.3-70b-instruct:free", "pricing": {"prompt": "0", "completion": "0"}},
            ]
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    models = fetch_provider_models("sk-or-test", "https://openrouter.ai/api/v1", client=client)
    assert models[0]["id"] == "meta-llama/llama-3.3-70b-instruct:free"
    assert models[0]["tier"] == "free"
    assert models[1]["id"] == "openai/gpt-4o-mini"
    assert models[1]["tier"] == "paid"
