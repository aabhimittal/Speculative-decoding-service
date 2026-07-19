# specd — speculative decoding as a service

Most speculative-decoding stacks bake the draft model in at load time. **specd**
is a serving layer where the **draft is swappable per request**, verification is
**batched** across concurrent sequences, and **acceptance-rate telemetry is a
first-class API** — including a live heatmap streamed over WebSocket.

The research question it's built to explore: **which draft for which prompt?**
A scheduler classifies each prompt's domain and runs a UCB1 bandit per domain
over the draft pool, optimizing estimated *wall-clock speedup* (acceptance
discounted by draft cost), not vanity acceptance rate.

```
┌──────────┐   POST /v1/generate    ┌─────────────────────────────────────┐
│  client   │ ─────────────────────▶ │  Engine (continuous batching)        │
└──────────┘   SSE token stream     │                                      │
                                    │  A. draft phase   γ proposals/seq    │
┌──────────┐   WS /ws/telemetry     │  B. verify phase  one batched target │
│ dashboard │ ◀───────────────────── │                   pass, γ+1 dists    │
└──────────┘   heatmap events       │  C. commit phase  rejection sampling │
                                    │                   + KV rollback      │
              ┌──────────────┐      └──────────┬──────────────────────────┘
              │ DraftScheduler│◀── step feedback │
              │ (UCB1/domain) │                 ▼
              └──────────────┘        ┌────────────────┐
                                      │   Telemetry     │→ heatmap, events,
                                      │ (EMA + ring)    │  WS broadcast
                                      └────────────────┘
```

## Quickstart

```bash
pip install -e ".[dev]"
specd                        # or: uvicorn --factory specd.api.server:create_app
```

Open **http://localhost:8000** for the live acceptance heatmap, then light it up:

```bash
python examples/loadgen.py --requests 40 --concurrency 8   # mixed-domain traffic
python examples/client.py "def fib(n): return" --draft auto  # streamed, per-step stats
```

The default backend is a **deterministic simulation**: target and drafts share
a context-dependent logit stream, and each draft tracks the target with a
per-domain *affinity* — so acceptance rates genuinely differ by (draft, domain)
and the bandit has something to learn, with zero GPUs and reproducible tests.

For real models: `pip install -e ".[hf]"` and

```bash
SPECD_BACKEND=hf SPECD_HF_TARGET=gpt2-large SPECD_HF_DRAFTS="gpt2:0.25,distilgpt2:0.15" specd
```

(target and drafts must share a tokenizer family).

## API

| Route | What |
|---|---|
| `POST /v1/generate` | Generate. `draft`: pool name \| `"auto"` (bandit) \| `"off"` (target-only baseline). `stream: true` → SSE (`start`, `scheduled`, `token`, `done`). |
| `GET /v1/drafts` | Draft pool + per-domain bandit stats. |
| `POST /v1/drafts` / `DELETE /v1/drafts/{name}` | Add/remove drafts at runtime (mock backend). New drafts are usable on the next request. |
| `GET /v1/telemetry` | Acceptance heatmap (per draft × domain: EMA + lifetime) and totals. |
| `GET /v1/telemetry/events` | Recent raw verification-step events. |
| `GET /v1/scheduler` | Bandit arm statistics per domain. |
| `WS /ws/telemetry` | Snapshot, then every step/request event live — feeds the dashboard. |

Example:

```bash
curl -s localhost:8000/v1/generate -X POST -H 'content-type: application/json' \
  -d '{"prompt": "solve 3*x + 7 = 22", "draft": "auto", "stream": false}' | jq .stats
```

```json
{
  "domain": "math", "draft": "draft-math-1b",
  "acceptance_rate": 0.71, "mean_accepted_per_step": 2.8, "tokens_per_s": 41.3
}
```

## How it works

**Speculative decoding** ([Leviathan et al. 2023](https://arxiv.org/abs/2211.17192)):
the draft proposes γ tokens autoregressively; the target verifies all γ+1
positions in a single forward pass; each token is accepted with probability
`min(1, p(x)/q(x))`, and the first rejection is resampled from the residual
`norm(max(p−q, 0))`. Output distribution is **provably identical** to the
target alone — the draft only changes speed. `tests/test_spec_decode.py`
checks this empirically (total-variation < 2% against the target).

**Continuous batching** (`specd/core/engine.py`): sequences join/leave the
batch every step. Each step runs draft proposals per sequence, then one
batched target verification (`target_extend_batch` when the backend offers
it), then commit + KV rollback. KV caches for the target and each draft are
tracked per sequence and truncated to the accepted prefix after every step;
because draft caches are keyed by `(sequence, draft)`, switching drafts costs
only a prefill on the new draft.

**Scheduler** (`specd/scheduler.py`): per-domain UCB1 over the pool. Reward
per step is `(accepted + 1) / (1 + γ·draft_cost)` — tokens committed per unit
of estimated compute — so a cheap draft with decent acceptance can beat an
expensive one with great acceptance. Every verification step feeds back into
the bandit; `POST /v1/generate` with `"draft": "auto"` emits a `scheduled`
SSE event explaining the choice.

**Telemetry** (`specd/telemetry.py`): every verification step updates a
per-(draft, domain) EMA and lifetime aggregates, appends to a bounded event
ring, and fans out to WebSocket subscribers through lossy bounded queues — a
slow dashboard tab can never back-pressure decoding.

## Layout

```
specd/
  core/spec_decode.py   rejection-sampling math (pure, tested for correctness)
  core/engine.py        continuous batching, KV bookkeeping, phases A/B/C
  core/request.py       request/sequence state + per-request stats
  scheduler.py          per-domain UCB1 draft selection
  telemetry.py          heatmap aggregates + pub/sub event stream
  domains.py            prompt-domain classifier (hot-path heuristic)
  backends/base.py      target+draft-pool interface with KV contract
  backends/mock.py      deterministic simulation backend (default)
  backends/hf.py        HuggingFace transformers backend (optional)
  api/server.py         FastAPI routes, SSE + WebSocket
  static/index.html     live heatmap dashboard
tests/                  32 tests: math correctness, KV semantics, engine,
                        bandit convergence, HTTP/WS API
examples/               streaming client + mixed-domain load generator
```

## Development

```bash
pip install -e ".[dev]"
python -m pytest tests/ -q
```

Configuration is environment-driven (`SPECD_GAMMA`, `SPECD_MAX_BATCH`,
`SPECD_UCB_C`, `SPECD_BACKEND`, …) — see `specd/config.py`.

## License

MIT — see [LICENSE](LICENSE).
