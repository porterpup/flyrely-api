"""/health/database: up when Supabase answers, 503 when it is paused, unreachable or not configured."""

import httpx
import pytest
from fastapi.testclient import TestClient

import database_health
import main


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://db.test")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "anon")
    monkeypatch.setattr(database_health, "_last", (float("-inf"), False))
    calls = []

    def answer(result):
        async def get(self, url, **kw):
            calls.append(url)
            if isinstance(result, Exception):
                raise result
            return httpx.Response(result)
        monkeypatch.setattr(httpx.AsyncClient, "get", get)
        return TestClient(main.app).get("/health/database"), calls
    return answer


@pytest.mark.parametrize("status", [200, 401, 403])
def test_any_answer_from_the_database_is_up(probe, status):
    r, _ = probe(status)
    assert r.status_code == 200 and r.json() == {"database": "up"}


@pytest.mark.parametrize("result", [540, 503, httpx.ConnectError("no such host")])
def test_paused_or_unreachable_is_down(probe, result):
    r, _ = probe(result)
    assert r.status_code == 503


def test_not_configured_is_down(probe, monkeypatch):
    monkeypatch.delenv("SUPABASE_URL")
    r, calls = probe(200)
    assert r.status_code == 503 and calls == []


def test_answer_is_cached(probe):
    probe(200)
    _, calls = probe(200)
    assert len(calls) == 1
