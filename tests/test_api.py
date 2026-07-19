import json

import pytest
from fastapi.testclient import TestClient

from specd.api.server import create_app


@pytest.fixture
def client():
    with TestClient(create_app()) as c:
        yield c


def test_generate_blocking(client):
    r = client.post("/v1/generate", json={
        "prompt": "solve 2 + 2 equation", "max_new_tokens": 12,
        "draft": "auto", "stream": False, "seed": 1,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["domain"] == "math"
    assert body["stats"]["generated_tokens"] <= 12
    assert body["text"]


def test_generate_stream_sse(client):
    with client.stream("POST", "/v1/generate", json={
        "prompt": "hello streaming world", "max_new_tokens": 6,
        "draft": "draft-chat-350m", "seed": 2,
    }) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [ln for ln in r.iter_lines() if ln.startswith("event: ")]
    kinds = [e.split("event: ")[1] for e in events]
    assert kinds[0] == "start" and kinds[-1] == "done" and "token" in kinds


def test_unknown_draft_404(client):
    r = client.post("/v1/generate", json={"prompt": "x", "draft": "ghost"})
    assert r.status_code == 404


def test_draft_pool_crud(client):
    names = {d["name"] for d in client.get("/v1/drafts").json()["drafts"]}
    assert "draft-code-1b" in names

    r = client.post("/v1/drafts", json={
        "name": "draft-custom", "cost": 0.1,
        "affinity": {"science": 0.9}, "seed": 77,
    })
    assert r.status_code == 201
    assert "draft-custom" in {d["name"] for d in client.get("/v1/drafts").json()["drafts"]}

    # immediately usable at request time
    r = client.post("/v1/generate", json={
        "prompt": "quantum enzyme experiment", "max_new_tokens": 8,
        "draft": "draft-custom", "stream": False, "seed": 3,
    })
    assert r.status_code == 200 and r.json()["draft"] == "draft-custom"

    assert client.delete("/v1/drafts/draft-custom").status_code == 200
    assert client.delete("/v1/drafts/draft-custom").status_code == 404


def test_telemetry_snapshot_populates(client):
    client.post("/v1/generate", json={
        "prompt": "def f(): pass", "max_new_tokens": 10,
        "draft": "draft-code-1b", "stream": False, "seed": 4,
    })
    snap = client.get("/v1/telemetry").json()
    assert snap["total_requests"] >= 1
    cell = snap["heatmap"]["draft-code-1b"]["code"]
    assert cell["steps"] >= 1 and cell["ema_acceptance"] is not None
    events = client.get("/v1/telemetry/events").json()["events"]
    assert any(e["type"] == "step" for e in events)


def test_scheduler_endpoint(client):
    client.post("/v1/generate", json={
        "prompt": "hi there", "max_new_tokens": 6, "draft": "auto",
        "stream": False, "seed": 5,
    })
    snap = client.get("/v1/scheduler").json()
    assert any(snap.values())


def test_websocket_streams_snapshot_then_steps(client):
    with client.websocket_connect("/ws/telemetry") as ws:
        first = ws.receive_json()
        assert first["type"] == "snapshot"
        assert isinstance(first["drafts"], list) and first["drafts"]
        client.post("/v1/generate", json={
            "prompt": "live heatmap feed", "max_new_tokens": 6,
            "draft": "draft-tiny-68m", "stream": False, "seed": 6,
        })
        seen = set()
        for _ in range(20):
            seen.add(ws.receive_json()["type"])
            if "step" in seen and "request_end" in seen:
                break
        assert "step" in seen and "request_end" in seen


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "acceptance heatmap" in r.text.lower()
