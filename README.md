# specd — speculative decoding as a service

Most speculative-decoding stacks bake the draft model in at load time. **specd**
is a serving layer where the **draft and the speculation shape are chosen per
request**, verification is **batched** across concurrent sequences, and
**acceptance-rate telemetry is a first-class API** — including a live heatmap
streamed over WebSocket.

The research question it exists to explore: **which draft for which prompt?**
A scheduler classifies each prompt's domain and runs a UCB1 bandit per domain
over *plans* — a draft paired with a speculation shape — optimizing estimated
wall-clock speedup rather than vanity acceptance rate.

```
┌──────────┐   POST /v1/generate    ┌──────────────────────────────────────┐
│  client   │ ─────────────────────▶ │  Engine (continuous batching)         │
└──────────┘   SSE token stream     │                                       │
                                    │  A. draft   γ-chain or candidate tree │
┌──────────┐   WS /ws/telemetry     │  B. verify  one batched target pass   │
│ dashboard │ ◀───────────────────── │  C. commit  rejection sample + KV     │
└──────────┘   heatmap events       │             rollback                  │
                                    └───┬──────────────────────────┬────────┘
   ┌──────────────┐  step feedback      │                          │
   │  Scheduler    │◀────────────────────┤                          ▼
   │ UCB1 over     │                     │                 ┌────────────────┐
   │ (draft, mode) │                     ▼                 │   KV budget     │
   └──────────────┘            ┌────────────────┐          │  admission,     │
   ┌──────────────┐            │   Telemetry     │→ heatmap │  preemption,    │
   │ Adaptive γ    │◀───────────│ EMA + ring +   │  metrics │  prefix sharing │
   │ Draft health  │            │ WS broadcast   │          └────────────────┘
   └──────────────┘            └────────────────┘
```

## Quickstart

```bash
pip install -e ".[dev]"
specd                        # or: uvicorn --factory specd.api.server:create_app
```

Open **http://localhost:8000** for the live dashboard, then light it up:

```bash
python examples/loadgen.py --requests 40 --concurrency 8   # mixed-domain traffic
python examples/client.py "def fib(n): return" --draft auto  # streamed, per-step stats
specd-sweep                                                  # offline routing study
```

The default backend is a **deterministic simulation**: target and drafts share
a context-dependent logit stream, and each draft tracks the target with a
per-domain *affinity* — so acceptance rates genuinely differ by (draft, domain)
and the scheduler has something to learn, with zero GPUs and reproducible tests.

For real models: `pip install -e ".[hf]"` and

```bash
SPECD_BACKEND=hf SPECD_HF_TARGET=gpt2-large SPECD_HF_DRAFTS="gpt2:0.25,distilgpt2:0.15" specd
```

(target and drafts must share a tokenizer family).

## What routing actually buys

`specd-sweep` runs every (prompt, draft) pair offline and scores the routing
policies against each other. On the simulated pool:

```
draft                       chat          code       general          math       science
----------------------------------------------------------------------------------------
draft-chat-350m            0.720         0.119         0.442         0.124         0.176
draft-code-1b              0.199         0.832         0.198         0.256         0.218
draft-general-2b           0.452         0.447         0.460         0.485         0.527
draft-math-1b              0.191         0.226         0.182         0.825         0.279
draft-tiny-68m             0.144         0.108         0.112         0.164         0.146

oracle_per_prompt           mean speedup 2.333
routed_per_domain           mean speedup 2.333
best_static_draft           mean speedup 1.618
worst_static_draft          mean speedup 1.207
routing_gain_vs_best_static              +44.1%
```

Domain routing beats the best single static draft by **44%**, and picking the
draft badly costs 25% against picking it well. Honest caveat: per-domain
routing ties the per-prompt oracle here *because the simulation's affinities
are defined at domain granularity* — on real models the oracle would sit
strictly above, and the gap between the two is precisely the headroom a better
router would capture. That gap is the thing this platform exists to measure.

### Does tree speculation pay?

Trees are supposed to beat chains by proposing several candidates per position.
Measured through the engine, on the same prompt:

| plan | accepted tokens/step | estimated speedup |
|---|---|---|
| chain, γ=6, specialist draft | 4.25 | **2.38** |
| tree (2,2), specialist draft | 1.85 | 1.68 |
| chain, γ=3, cheap draft | 0.56 | **1.43** |
| tree (4,2), cheap draft | 0.68 | 1.20 |
| tree (4,4,4), cheap draft | 0.92 | 0.65 |

Branching reliably buys accepted tokens per step — and still loses, because
this implementation spends a **full draft forward per tree node**. That is the
honest result for this cost model, and it is why production tree-speculation
systems use several cheap prediction heads instead of re-running a draft model
per node. Because the bandit is scored on tokens-per-compute rather than
acceptance, it discovers this on its own and settles on chain
(`test_scheduler_learns_that_wide_trees_do_not_pay_here`). Send
`"mode": "auto"` and the choice is made per domain from measured data.

## API

| Route | What |
|---|---|
| `POST /v1/generate` | Generate. `draft`: pool name \| `"auto"` \| `"off"`. `mode`: `"chain"` \| `"tree"` \| `"auto"`. Also `gamma`, `tree_widths`, `priority`, `deadline_s`, `seed`. `stream: true` → SSE. |
| `POST /v1/requests/{id}/cancel` | Cancel an in-flight request. |
| `GET/POST /v1/drafts`, `DELETE /v1/drafts/{name}` | Inspect and hot-edit the pool; new drafts are usable on the next request. |
| `POST /v1/drafts/{name}/reset` | Clear a draft's circuit breaker. |
| `GET /v1/telemetry`, `/v1/telemetry/events` | Acceptance heatmap and raw step events. |
| `GET /v1/scheduler`, `/v1/adaptive` | Bandit arms; per-(draft, domain) γ and α. |
| `GET /v1/kv`, `/v1/health` | Block budget, sharing, preemptions; breaker and queue state. |
| `POST /v1/state/save`, `/v1/state/load` | Persist and restore learned state. |
| `GET /metrics`, `/healthz`, `/readyz` | Prometheus exposition and probes. |
| `WS /ws/telemetry` | Snapshot, then every step and request event live. |

```bash
curl -s localhost:8000/v1/generate -X POST -H 'content-type: application/json' \
  -d '{"prompt": "solve 3*x + 7 = 22", "draft": "auto", "mode": "auto", "stream": false}'
```

```json
{"domain": "math", "draft": "draft-math-1b", "mode": "chain",
 "stats": {"acceptance_rate": 0.71, "estimated_speedup": 2.04, "tokens_per_s": 41.3}}
```

## How it works

**Speculative decoding** ([Leviathan et al. 2023](https://arxiv.org/abs/2211.17192)):
the draft proposes γ tokens; the target verifies all γ+1 positions in one
forward; each token is accepted with probability `min(1, p(x)/q(x))`, and the
first rejection is resampled from `norm(max(p−q, 0))`. **Tree speculation**
([Miao et al. 2023](https://arxiv.org/abs/2305.09781)) generalizes this to
several candidates per position, tested in order against a residual target
distribution. Both are distribution-preserving: the committed tokens follow the
target exactly, whatever the draft does. That is asserted three ways — on the
sampling math, on the tree rule, and end-to-end through the engine against a
measured sampling-noise floor.

**Continuous batching** (`specd/core/engine.py`): sequences join and leave the
batch every step. Chain and target-only sequences share one batched target
call; tree sequences resolve their candidate paths in the same step. KV caches
for the target and each draft are tracked per sequence — chain speculation
rolls back rejected tokens, tree speculation scores paths without committing
them and needs no rollback. Draft caches are keyed by `(sequence, draft)`, so
switching drafts costs only a prefill on the new one.

**Scheduler** (`specd/scheduler.py`): per-domain UCB1 over (draft, mode) plans.
Reward is `committed tokens / estimated compute`, where compute counts the
target pass, every draft forward, and a tree's extra verified positions — so
chain and tree arms compete on one scale, and a cheap draft with mediocre
acceptance can legitimately beat an expensive one.

**Adaptive γ** (`specd/adaptive.py`): speculation depth is not a static knob.
For per-token acceptance α the expected yield is `(1−α^(γ+1))/(1−α)` against a
cost of `1 + γ·c`; the controller maximizes that ratio from an EMA of α, per
(draft, domain). Measured α of 0.2 gives γ=1; 0.97 gives γ=16.

**Draft health** (`specd/health.py`): a regressed draft still produces *correct*
output — the target verifies everything — so the only symptom is silently
collapsing throughput. Acceptance rate is therefore the health signal. Each
draft gets a circuit breaker (closed → open → half-open probes) tripped by
error rate or an acceptance floor; open drafts leave `auto` selection, and an
explicitly requested broken draft fails over with a `draft_fallback` event.
If every draft is broken the pool is used anyway: degraded throughput beats
refusing to serve.

**KV budget** (`specd/core/kv.py`): block-level accounting with admission
control, recompute-based preemption, and prefix sharing. Admission reserves a
worst-case step, and the budget is re-checked after every step because
sequences also grow — checking only at admission is how a serving layer ends
up failing an allocation mid-step. Under pressure the newest, lowest-priority
sequence is evicted back to the queue; its committed tokens survive, only its
caches are rebuilt. The last running sequence is never evicted, so the engine
cannot livelock.

**Telemetry** (`specd/telemetry.py`): per-(draft × domain) EMA, lifetime
aggregates, a bounded event ring, and lossy bounded pub/sub — a stalled
dashboard tab can never back-pressure decoding. Exported to Prometheus and
streamed to the dashboard.

## Layout

```
specd/
  core/spec_decode.py   chain rejection sampling (pure, distribution-tested)
  core/tree.py          candidate trees + multi-candidate sampling
  core/engine.py        continuous batching, KV bookkeeping, phases A/B/C
  core/kv.py            block budget, admission, preemption, prefix sharing
  core/request.py       request state, priorities, deadlines, per-request stats
  scheduler.py          per-domain UCB1 over (draft, mode) plans
  adaptive.py           online γ control from measured acceptance
  health.py             draft circuit breakers and failover
  telemetry.py          heatmap aggregates + pub/sub event stream
  metrics.py            Prometheus exposition
  persistence.py        durable bandit and γ state
  domains.py            prompt-domain classifier (hot-path heuristic)
  backends/             interface, deterministic mock, optional HuggingFace
  eval/sweep.py         offline routing study (oracle vs routed vs static)
  api/server.py         FastAPI routes, SSE + WebSocket
  static/index.html     live dashboard
tests/                  153 tests
examples/               streaming client + mixed-domain load generator
```

## Tests

```bash
python -m pytest tests/ -q      # 153 tests
```

Beyond unit coverage, the suite pins down the two properties that matter.
**Correctness**: committed tokens match the target distribution for chain and
tree alike, checked end-to-end through the engine against the sampling-noise
floor rather than an arbitrary threshold. **Liveness under abuse**: fault
injection into the draft and target phases, drafts deleted mid-flight, an empty
pool, oversized and empty and unicode prompts, extreme temperatures, degenerate
distributions, γ clamping, exact `max_new_tokens=1` accounting, deadline expiry
while queued and while running, queue-full load shedding, cancellation races,
KV exhaustion forcing preemption, a stalled WebSocket subscriber, and 100
concurrent requests mixing every mode, draft, priority and γ — all required to
reach a terminal state with no lost or duplicated tokens.

## Configuration

Environment-driven — see `specd/config.py`. Notable: `SPECD_GAMMA`,
`SPECD_ADAPTIVE_GAMMA`, `SPECD_TREE_WIDTHS`, `SPECD_MAX_BATCH`,
`SPECD_KV_BLOCKS`, `SPECD_ACCEPTANCE_FLOOR`, `SPECD_UCB_C`,
`SPECD_STATE_PATH` (enables state persistence across restarts),
`SPECD_BACKEND`.

## License

MIT — see [LICENSE](LICENSE).
