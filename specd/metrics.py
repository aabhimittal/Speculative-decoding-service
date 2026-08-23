"""Prometheus text exposition.

Acceptance rate is the metric an operator actually alerts on: a drop is the
early warning for a bad draft rollout, a traffic-mix shift, or a scheduler
stuck on a stale arm. Everything the dashboard shows is exported here as
labelled series so it lands in the same place as the rest of the fleet's
telemetry.
"""

from __future__ import annotations


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _line(name: str, labels: dict[str, str], value) -> str:
    if value is None:
        return ""
    label_str = ",".join(f'{k}="{_escape(str(v))}"' for k, v in labels.items())
    return f"{name}{{{label_str}}} {value}\n" if label_str else f"{name} {value}\n"


def render(*, telemetry, scheduler, adaptive=None, health=None, kv=None,
           engine_stats: dict | None = None) -> str:
    """Render the full metric set in Prometheus text format (v0.0.4)."""
    snap = telemetry.snapshot()
    out: list[str] = []

    out.append("# HELP specd_uptime_seconds Seconds since the service started.\n"
               "# TYPE specd_uptime_seconds gauge\n")
    out.append(_line("specd_uptime_seconds", {}, snap["uptime_s"]))
    out.append("# HELP specd_requests_total Requests admitted.\n"
               "# TYPE specd_requests_total counter\n")
    out.append(_line("specd_requests_total", {}, snap["total_requests"]))
    out.append("# HELP specd_generated_tokens_total Tokens returned to clients.\n"
               "# TYPE specd_generated_tokens_total counter\n")
    out.append(_line("specd_generated_tokens_total", {}, snap["total_generated_tokens"]))

    out.append("# HELP specd_acceptance_rate Lifetime acceptance rate per draft and domain.\n"
               "# TYPE specd_acceptance_rate gauge\n")
    for draft, domains in snap["heatmap"].items():
        for domain, cell in domains.items():
            labels = {"draft": draft, "domain": domain}
            out.append(_line("specd_acceptance_rate", labels, cell["acceptance_rate"]))
            out.append(_line("specd_acceptance_rate_ema", labels, cell["ema_acceptance"]))
            out.append(_line("specd_proposed_tokens_total", labels, cell["proposed"]))
            out.append(_line("specd_accepted_tokens_total", labels, cell["accepted"]))
            out.append(_line("specd_verify_steps_total", labels, cell["steps"]))

    out.append("# HELP specd_scheduler_mean_speedup Bandit arm mean estimated speedup.\n"
               "# TYPE specd_scheduler_mean_speedup gauge\n")
    for domain, arms in scheduler.snapshot().items():
        for draft, arm in arms.items():
            labels = {"draft": draft, "domain": domain}
            out.append(_line("specd_scheduler_mean_speedup", labels, arm["mean_speedup"]))
            out.append(_line("specd_scheduler_pulls_total", labels, arm["pulls"]))

    if adaptive is not None:
        out.append("# HELP specd_adaptive_gamma Speculation depth chosen per draft and domain.\n"
                   "# TYPE specd_adaptive_gamma gauge\n")
        for draft, domains in adaptive.snapshot().items():
            for domain, entry in domains.items():
                labels = {"draft": draft, "domain": domain}
                out.append(_line("specd_adaptive_gamma", labels, entry["gamma"]))
                out.append(_line("specd_adaptive_alpha", labels, entry["alpha"]))

    if health is not None:
        out.append("# HELP specd_draft_breaker_open 1 when a draft's circuit breaker is open.\n"
                   "# TYPE specd_draft_breaker_open gauge\n")
        for draft, h in health.snapshot().items():
            out.append(_line("specd_draft_breaker_open", {"draft": draft},
                             1 if h["state"] == "open" else 0))
            out.append(_line("specd_draft_breaker_trips_total", {"draft": draft}, h["trips"]))

    if kv is not None:
        k = kv.snapshot()
        out.append("# HELP specd_kv_blocks_used KV blocks currently allocated.\n"
                   "# TYPE specd_kv_blocks_used gauge\n")
        out.append(_line("specd_kv_blocks_used", {}, k["used_blocks"]))
        out.append(_line("specd_kv_blocks_total", {}, k["total_blocks"]))
        out.append(_line("specd_kv_preemptions_total", {}, k["preemptions"]))
        out.append(_line("specd_kv_shared_blocks_total", {}, k["shared_blocks_saved"]))

    for key, value in (engine_stats or {}).items():
        out.append(_line(f"specd_engine_{key}", {}, value))

    return "".join(out)
