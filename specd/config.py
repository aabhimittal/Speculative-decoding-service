"""Service configuration, overridable via SPECD_* environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    return default if raw is None else raw.strip().lower() in ("1", "true", "yes", "on")


def _env_widths(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return tuple(int(x) for x in raw.replace(" ", "").split(",") if x)


@dataclass
class EngineConfig:
    # speculative decoding
    default_gamma: int = _env_int("SPECD_GAMMA", 4)          # draft tokens per step
    max_gamma: int = _env_int("SPECD_MAX_GAMMA", 16)
    default_temperature: float = _env_float("SPECD_TEMPERATURE", 0.8)

    # continuous batching
    max_batch_size: int = _env_int("SPECD_MAX_BATCH", 32)
    max_waiting: int = _env_int("SPECD_MAX_WAITING", 256)
    step_yield_s: float = 0.0        # cooperative yield between engine steps

    # limits
    max_new_tokens: int = _env_int("SPECD_MAX_NEW_TOKENS", 1024)
    max_prompt_tokens: int = _env_int("SPECD_MAX_PROMPT_TOKENS", 4096)

    # scheduler (bandit)
    ucb_exploration: float = _env_float("SPECD_UCB_C", 0.35)
    min_samples_before_exploit: int = _env_int("SPECD_MIN_SAMPLES", 3)

    # telemetry
    ema_alpha: float = _env_float("SPECD_EMA_ALPHA", 0.08)
    event_ring_size: int = _env_int("SPECD_EVENT_RING", 4096)

    # adaptive gamma
    adaptive_gamma: bool = _env_bool("SPECD_ADAPTIVE_GAMMA", True)
    adaptive_min_samples: int = _env_int("SPECD_ADAPTIVE_MIN_SAMPLES", 8)

    # tree speculation
    tree_widths: tuple[int, ...] = _env_widths("SPECD_TREE_WIDTHS", (4, 2, 2))
    max_tree_nodes: int = _env_int("SPECD_MAX_TREE_NODES", 64)
    tree_position_cost: float = _env_float("SPECD_TREE_POSITION_COST", 0.02)

    # KV budget / admission control
    kv_enabled: bool = _env_bool("SPECD_KV_BUDGET", True)
    kv_total_blocks: int = _env_int("SPECD_KV_BLOCKS", 8192)
    kv_block_size: int = _env_int("SPECD_KV_BLOCK_SIZE", 16)

    # draft health / circuit breaking
    health_enabled: bool = _env_bool("SPECD_HEALTH", True)
    acceptance_floor: float = _env_float("SPECD_ACCEPTANCE_FLOOR", 0.05)
    breaker_cooldown_s: float = _env_float("SPECD_BREAKER_COOLDOWN", 30.0)

    # request lifecycle
    queue_timeout_s: float = _env_float("SPECD_QUEUE_TIMEOUT", 0.0)  # 0 = no limit


@dataclass
class ServerConfig:
    host: str = os.environ.get("SPECD_HOST", "0.0.0.0")
    port: int = _env_int("SPECD_PORT", 8000)
    backend: str = os.environ.get("SPECD_BACKEND", "mock")   # "mock" | "hf"
    hf_target: str = os.environ.get("SPECD_HF_TARGET", "gpt2-large")
    hf_drafts: str = os.environ.get("SPECD_HF_DRAFTS", "gpt2,distilgpt2")
    state_path: str = os.environ.get("SPECD_STATE_PATH", "")   # "" disables persistence
    engine: EngineConfig = field(default_factory=EngineConfig)
