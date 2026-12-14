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
    {"api_key": "abc", "base_url": "ftp://example.com"},
    {"api_key": "abc", "extra_field": 1},
])
def test_runtime_llm_config_validation(client, payload):
    assert client.post("/api/llm/config", json=payload).status_code == 422
