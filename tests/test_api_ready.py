"""Tests for GET /api/ready — readiness gating on TALKIES_PRELOAD residency.

The orchestrator holds a pod out of Service rotation until every
TALKIES_PRELOAD slug is actually resident (first-boot prefetch + model load
can take minutes on a cold shared filesystem). 200 when all loaded (or when
PRELOAD is empty — nothing promised, nothing pending), 503 while any
preloaded model is still loading. /api/ready joins /healthz on the
bearer-token exempt list so probes work when TALKIES_AUTH_TOKEN is set.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# talkies.server reads env at import time (MODELS_FILE must exist and hold a
# non-empty registry, or load_registry raises). Point it at a throwaway
# registry BEFORE importing the server module.
_TMP = tempfile.mkdtemp(prefix="talkies-api-ready-tests-")
_REGISTRY = Path(_TMP) / "models.json"
_REGISTRY.write_text(
    json.dumps(
        {
            "models": {
                "whisper-test": {"repo": "org/fake-whisper", "executor": "whisper"}
            }
        }
    )
)
os.environ["TALKIES_MODELS_FILE"] = str(_REGISTRY)
os.environ.setdefault("TALKIES_DATA_DIR", str(Path(_TMP) / "data"))

import talkies.server as server  # noqa: E402  (env must be set first)
from talkies.auth import BearerAuthMiddleware, _EXEMPT_PATHS  # noqa: E402


class FakeBackend:
    def __init__(self, loaded: bool) -> None:
        self._loaded = loaded

    def loaded(self) -> bool:
        return self._loaded


@pytest.fixture()
def client() -> TestClient:
    # No context manager → lifespan (preload, sweepers, MCP session manager)
    # never runs; only routing + middleware are exercised.
    return TestClient(server.app)


def _set_state(monkeypatch, preload: list[str], loaded: dict[str, bool]) -> None:
    monkeypatch.setattr(
        server, "BACKENDS", {m: FakeBackend(v) for m, v in loaded.items()}
    )
    monkeypatch.setattr(server.config, "PRELOAD", preload)


def test_ready_200_when_all_preloaded_loaded(monkeypatch, client):
    _set_state(monkeypatch, ["whisper-test"], {"whisper-test": True})
    r = client.get("/api/ready")
    assert r.status_code == 200
    assert r.json()["ready"] is True


def test_ready_503_while_preload_loading(monkeypatch, client):
    _set_state(monkeypatch, ["whisper-test"], {"whisper-test": False})
    r = client.get("/api/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["ready"] is False
    assert body["waiting_for"] == ["whisper-test"]


def test_ready_200_when_preload_empty(monkeypatch, client):
    _set_state(monkeypatch, [], {})
    r = client.get("/api/ready")
    assert r.status_code == 200
    assert r.json()["ready"] is True


def test_ready_ignores_unknown_preload_slug(monkeypatch, client):
    """A PRELOAD slug missing from the registry can never load (preload
    warns + skips it) — it must not pin readiness at 503 forever."""
    _set_state(monkeypatch, ["no-such-slug"], {})
    r = client.get("/api/ready")
    assert r.status_code == 200


def test_ready_503_when_any_preload_slug_still_loading(monkeypatch, client):
    _set_state(
        monkeypatch,
        ["whisper-test", "second-model"],
        {"whisper-test": True, "second-model": False},
    )
    r = client.get("/api/ready")
    assert r.status_code == 503
    assert r.json()["waiting_for"] == ["second-model"]


def test_api_ready_is_auth_exempt(monkeypatch):
    """/api/ready must stay reachable without the bearer token (probe path),
    while ordinary routes stay protected."""
    assert "/api/ready" in _EXEMPT_PATHS
    assert "/healthz" in _EXEMPT_PATHS

    reached: list[str] = []

    async def app(scope, receive, send):
        reached.append(scope["path"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def drive(path: str, headers: list[tuple[bytes, bytes]]) -> int:
        status = {"code": None}
        scope = {
            "type": "http",
            "method": "GET",
            "path": path,
            "headers": headers,
        }

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]

        mw = BearerAuthMiddleware(app, token="secret-token")
        await mw(scope, receive, send)
        return status["code"]  # type: ignore[return-value]

    got = asyncio.run(drive("/api/ready", []))
    assert got == 200, "/api/ready was not exempt from bearer auth"
    assert reached == ["/api/ready"]

    got = asyncio.run(drive("/healthz", []))
    assert got == 200

    got = asyncio.run(drive("/api/ps", []))
    assert got == 401, "non-probe route lost bearer protection"

    got = asyncio.run(drive("/api/ready", [(b"authorization", b"Bearer secret-token")]))
    assert got == 200
