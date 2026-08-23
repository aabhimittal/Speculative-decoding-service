"""HTTP/WebSocket API for the speculative-decoding service.

    POST /v1/generate              generate (SSE stream or blocking JSON)
    POST /v1/requests/{id}/cancel  cancel an in-flight request
    GET  /v1/drafts                draft pool + bandit stats + breaker state
    POST /v1/drafts                register a draft at runtime (mock backend)
    DELETE /v1/drafts/{name}       remove a draft from the pool
    POST /v1/drafts/{name}/reset   clear a draft's circuit breaker
    GET  /v1/telemetry             acceptance heatmap + service totals
    GET  /v1/telemetry/events      recent raw step events
    GET  /v1/scheduler             bandit arm statistics
    GET  /v1/adaptive              per-(draft,domain) γ and acceptance estimates
    GET  /v1/kv                    KV block budget, sharing, preemptions
    GET  /v1/health                draft breakers + engine queue state
    POST /v1/state/save            persist learned state to disk
    POST /v1/state/load            restore learned state from disk
    GET  /metrics                  Prometheus exposition
    GET  /healthz, /readyz         liveness and readiness probes
    WS   /ws/telemetry             snapshot + live step events (heatmap feed)
    GET  /                         live heatmap dashboard
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from specd import metrics as metrics_mod
from specd import persistence
from specd.backends.mock import MockBackend, MockDraft
from specd.backends.base import DraftSpec
from specd.config import ServerConfig
from specd.core.engine import Engine, QueueFull
from specd.core.request import GenParams

_STATIC = Path(__file__).resolve().parent.parent / "static"


class GenerateBody(BaseModel):
    prompt: str
    max_new_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0.8, gt=0.0, le=4.0)
    gamma: int | None = Field(default=None, ge=1)
    draft: str = "auto"           # pool name | "auto" | "off"
    mode: str = Field(default="chain", pattern="^(chain|tree|auto)$")
    tree_widths: list[int] | None = None
    priority: int = 0             # higher is served first, preempted last
    deadline_s: float | None = Field(default=None, gt=0.0)
    seed: int | None = None
    stream: bool = True


class RegisterDraftBody(BaseModel):
    name: str
    cost: float = Field(default=0.15, gt=0.0)
    description: str = ""
    seed: int = 99
    affinity: dict[str, float] = Field(default_factory=dict)
    default_affinity: float = Field(default=0.5, ge=0.0, le=1.0)


def build_backend(cfg: ServerConfig):
    if cfg.backend == "hf":
        from specd.backends.hf import HFBackend
        drafts = {}
        for item in cfg.hf_drafts.split(","):
            name, _, cost = item.strip().partition(":")
            drafts[name] = float(cost) if cost else 0.2
        return HFBackend(target_model=cfg.hf_target, draft_models=drafts)
    return MockBackend()


def create_app(config: ServerConfig | None = None, engine: Engine | None = None) -> FastAPI:
    cfg = config or ServerConfig()
    eng = engine or Engine(build_backend(cfg), cfg.engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if cfg.state_path:
            persistence.load_state(cfg.state_path, eng.scheduler, eng.adaptive)
        await eng.start()
        yield
        await eng.stop()
        if cfg.state_path:
            # learned state is expensive to reacquire; keep it across restarts
            persistence.save_state(cfg.state_path, eng.scheduler, eng.adaptive)

    app = FastAPI(title="specd", version="0.1.0", lifespan=lifespan)
    app.state.engine = eng

    # -- generation ---------------------------------------------------------
    @app.post("/v1/generate")
    async def generate(body: GenerateBody):
        if body.tree_widths is not None and (
            not body.tree_widths or any(w < 1 for w in body.tree_widths)
        ):
            raise HTTPException(422, "tree_widths must be positive integers")
        params = GenParams(
            prompt=body.prompt, max_new_tokens=body.max_new_tokens,
            temperature=body.temperature, gamma=body.gamma,
            draft=body.draft, seed=body.seed, mode=body.mode,
            tree_widths=tuple(body.tree_widths) if body.tree_widths else None,
            priority=body.priority, deadline_s=body.deadline_s,
        )
        try:
            seq = await eng.submit(params)
        except KeyError as e:
            raise HTTPException(404, str(e.args[0]))
        except QueueFull as e:
            raise HTTPException(429, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))

        if body.stream:
            async def sse():
                yield f"event: start\ndata: {json.dumps({'request_id': seq.request_id, 'domain': seq.domain, 'draft': seq.draft_name or 'off'})}\n\n"
                while True:
                    event = await seq.events.get()
                    yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    if event["type"] == "done":
                        return
            return StreamingResponse(sse(), media_type="text/event-stream")

        token_ids: list[int] = []
        stats = None
        while True:
            event = await seq.events.get()
            if event["type"] == "token":
                token_ids.append(event["token_id"])
            elif event["type"] == "done":
                stats = event["stats"]
                break
        return {
            "request_id": seq.request_id,
            "domain": seq.domain,
            "draft": seq.draft_name or "off",
            "mode": seq.mode,
            "text": eng.backend.detokenize(token_ids),
            "stats": stats,
        }

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel(request_id: str):
        if not eng.cancel(request_id):
            raise HTTPException(404, "unknown or already-finished request")
        return {"cancelled": request_id}

    # -- draft pool ---------------------------------------------------------
    @app.get("/v1/drafts")
    async def drafts():
        health = eng.health.snapshot()
        return {
            "drafts": [
                {"name": d.name, "cost": d.cost, "description": d.description,
                 "health": health.get(d.name, {"state": "closed"})}
                for d in eng.backend.list_drafts()
            ],
            "scheduler": eng.scheduler.snapshot(),
        }

    @app.post("/v1/drafts/{name}/reset")
    async def reset_draft(name: str):
        if name not in {d.name for d in eng.backend.list_drafts()}:
            raise HTTPException(404, f"unknown draft {name!r}")
        eng.health.reset(name)
        return {"reset": name, "health": eng.health.snapshot().get(name)}

    @app.post("/v1/drafts", status_code=201)
    async def register_draft(body: RegisterDraftBody):
        if not isinstance(eng.backend, MockBackend):
            raise HTTPException(501, "runtime draft registration requires the mock backend")
        eng.backend.register_draft(MockDraft(
            spec=DraftSpec(name=body.name, cost=body.cost, description=body.description),
            seed=body.seed, affinity=body.affinity,
            default_affinity=body.default_affinity,
        ))
        return {"registered": body.name}

    @app.delete("/v1/drafts/{name}")
    async def remove_draft(name: str):
        pool = {d.name for d in eng.backend.list_drafts()}
        if name not in pool:
            raise HTTPException(404, f"unknown draft {name!r}")
        if len(pool) == 1:
            raise HTTPException(409, "cannot remove the last draft in the pool")
        if not isinstance(eng.backend, MockBackend):
            raise HTTPException(501, "runtime draft removal requires the mock backend")
        eng.backend.remove_draft(name)
        return {"removed": name}

    # -- telemetry ----------------------------------------------------------
    @app.get("/v1/telemetry")
    async def telemetry():
        return eng.telemetry.snapshot()

    @app.get("/v1/telemetry/events")
    async def telemetry_events(limit: int = 100):
        return {"events": eng.telemetry.recent_events(limit)}

    @app.get("/v1/scheduler")
    async def scheduler():
        return eng.scheduler.snapshot()

    @app.get("/v1/adaptive")
    async def adaptive():
        costs = {d.name: d.cost for d in eng.backend.list_drafts()}
        return {"enabled": eng.adaptive.enabled, "gamma": eng.adaptive.snapshot(costs)}

    @app.get("/v1/kv")
    async def kv():
        return eng.kv.snapshot()

    @app.get("/v1/health")
    async def health():
        return {"drafts": eng.health.snapshot(), "engine": eng.stats(),
                "kv": eng.kv.snapshot()}

    @app.get("/healthz", response_class=PlainTextResponse)
    async def healthz():
        return "ok"

    @app.get("/readyz", response_class=PlainTextResponse)
    async def readyz():
        if not eng.backend.list_drafts():
            raise HTTPException(503, "no drafts loaded")
        return "ready"

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus():
        return metrics_mod.render(
            telemetry=eng.telemetry, scheduler=eng.scheduler,
            adaptive=eng.adaptive, health=eng.health, kv=eng.kv,
            engine_stats=eng.stats(),
        )

    @app.post("/v1/state/save")
    async def state_save():
        if not cfg.state_path:
            raise HTTPException(409, "SPECD_STATE_PATH is not configured")
        persistence.save_state(cfg.state_path, eng.scheduler, eng.adaptive)
        return {"saved": cfg.state_path}

    @app.post("/v1/state/load")
    async def state_load():
        if not cfg.state_path:
            raise HTTPException(409, "SPECD_STATE_PATH is not configured")
        loaded = persistence.load_state(cfg.state_path, eng.scheduler, eng.adaptive)
        return {"loaded": loaded, "path": cfg.state_path}

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket):
        await ws.accept()
        queue = eng.telemetry.subscribe()
        try:
            await ws.send_json({
                "type": "snapshot",
                **eng.telemetry.snapshot(),
                "drafts": [d.name for d in eng.backend.list_drafts()],
            })
            while True:
                event = await queue.get()
                await ws.send_json(event)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            eng.telemetry.unsubscribe(queue)

    # -- dashboard ----------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (_STATIC / "index.html").read_text()

    return app


def main() -> None:
    import uvicorn
    cfg = ServerConfig()
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
