"""Service configuration, overridable via SPECD_* environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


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


@dataclass
class ServerConfig:
    host: str = os.environ.get("SPECD_HOST", "0.0.0.0")
    port: int = _env_int("SPECD_PORT", 8000)
    backend: str = os.environ.get("SPECD_BACKEND", "mock")   # "mock" | "hf"
    hf_target: str = os.environ.get("SPECD_HF_TARGET", "gpt2-large")
    hf_drafts: str = os.environ.get("SPECD_HF_DRAFTS", "gpt2,distilgpt2")
    engine: EngineConfig = field(default_factory=EngineConfig)
