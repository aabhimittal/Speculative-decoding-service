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


# -- new subsystems ---------------------------------------------------------
def test_generate_in_tree_mode(client):
    r = client.post("/v1/generate", json={
        "prompt": "def tree(): pass", "max_new_tokens": 16, "mode": "tree",
        "tree_widths": [3, 2], "draft": "draft-code-1b", "stream": False, "seed": 1,
    })
    assert r.status_code == 200
    assert r.json()["mode"] == "tree"
    assert r.json()["stats"]["generated_tokens"] > 0


def test_invalid_mode_and_tree_widths_are_rejected(client):
    assert client.post("/v1/generate", json={"prompt": "x", "mode": "spiral"}).status_code == 422
    assert client.post("/v1/generate", json={
        "prompt": "x", "mode": "tree", "tree_widths": [0]}).status_code == 422
    assert client.post("/v1/generate", json={
        "prompt": "x", "temperature": 0}).status_code == 422
    assert client.post("/v1/generate", json={
        "prompt": "x", "max_new_tokens": 0}).status_code == 422
    assert client.post("/v1/generate", json={
        "prompt": "x", "deadline_s": -1}).status_code == 422


def test_priority_and_deadline_are_accepted(client):
    r = client.post("/v1/generate", json={
        "prompt": "urgent work", "max_new_tokens": 8, "priority": 5,
        "deadline_s": 30.0, "draft": "draft-tiny-68m", "stream": False, "seed": 2,
    })
    assert r.status_code == 200


def test_adaptive_endpoint_reports_gamma(client):
    for seed in range(4):
        client.post("/v1/generate", json={
            "prompt": "def f(): return 1", "max_new_tokens": 32,
            "draft": "draft-code-1b", "stream": False, "seed": seed})
    body = client.get("/v1/adaptive").json()
    assert body["enabled"] is True
    entry = body["gamma"]["draft-code-1b"]["code"]
    assert entry["gamma"] >= 1 and 0.0 <= entry["alpha"] <= 1.0


def test_kv_endpoint_reports_the_budget(client):
    body = client.get("/v1/kv").json()
    assert body["total_blocks"] > 0 and body["free_blocks"] >= 0


def test_health_endpoints(client):
    assert client.get("/healthz").text == "ok"
    assert client.get("/readyz").text == "ready"
    body = client.get("/v1/health").json()
    assert "drafts" in body and "engine" in body and "kv" in body


def test_draft_listing_includes_breaker_state(client):
    entry = client.get("/v1/drafts").json()["drafts"][0]
    assert entry["health"]["state"] in ("closed", "open", "half_open")


def test_breaker_reset_endpoint(client):
    assert client.post("/v1/drafts/draft-code-1b/reset").status_code == 200
    assert client.post("/v1/drafts/ghost/reset").status_code == 404


def test_prometheus_metrics_endpoint(client):
    client.post("/v1/generate", json={
        "prompt": "def f(): pass", "max_new_tokens": 12,
        "draft": "draft-code-1b", "stream": False, "seed": 5})
    text = client.get("/metrics").text
    assert text.startswith("# HELP")
    assert "specd_acceptance_rate{" in text
    assert "specd_engine_running" in text


def test_state_endpoints_require_configuration(client):
    assert client.post("/v1/state/save").status_code == 409
    assert client.post("/v1/state/load").status_code == 409


def test_state_endpoints_persist_when_configured(tmp_path):
    from specd.config import ServerConfig
    from specd.api.server import create_app

    cfg = ServerConfig()
    cfg.state_path = str(tmp_path / "state.json")
    with TestClient(create_app(cfg)) as c:
        c.post("/v1/generate", json={
            "prompt": "def f(): pass", "max_new_tokens": 12,
            "draft": "draft-code-1b", "stream": False, "seed": 7})
        assert c.post("/v1/state/save").status_code == 200
        assert c.post("/v1/state/load").json()["loaded"] is True
    assert (tmp_path / "state.json").exists()


def test_learned_state_survives_a_restart(tmp_path):
    """Boot, learn, shut down, boot again — the bandit keeps what it knew."""
    from specd.config import ServerConfig
    from specd.api.server import create_app

    path = str(tmp_path / "state.json")
    cfg = ServerConfig()
    cfg.state_path = path
    with TestClient(create_app(cfg)) as c:
        for seed in range(6):
            c.post("/v1/generate", json={
                "prompt": "def f(): pass", "max_new_tokens": 24,
                "draft": "auto", "stream": False, "seed": seed})
        before = c.get("/v1/scheduler").json()
    assert before

    cfg2 = ServerConfig()
    cfg2.state_path = path
    with TestClient(create_app(cfg2)) as c2:
        assert c2.get("/v1/scheduler").json() == before


def test_websocket_reports_mode_on_tree_steps(client):
    with client.websocket_connect("/ws/telemetry") as ws:
        assert ws.receive_json()["type"] == "snapshot"
        client.post("/v1/generate", json={
            "prompt": "tree over the wire", "max_new_tokens": 8, "mode": "tree",
            "draft": "draft-tiny-68m", "stream": False, "seed": 8})
        for _ in range(20):
            ev = ws.receive_json()
            if ev["type"] == "step":
                assert ev["mode"] == "tree" and ev["nodes"] > 0
                return
        pytest.fail("no step event observed")
