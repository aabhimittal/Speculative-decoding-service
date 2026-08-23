"""Durable learned state.

The bandit's per-domain arm statistics and the γ controller's acceptance
estimates are the only things the service learns, and they take real traffic
to acquire. Losing them on every deploy means every rollout re-explores the
pool at the expense of live requests. This persists them as plain JSON —
small, human-readable, diffable — and reloads on boot.

Loading is deliberately forgiving: unknown drafts (a model retired since the
snapshot) and malformed entries are skipped rather than fatal, because a
corrupt state file must degrade to "cold start", never to "service down".
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

log = logging.getLogger("specd.persistence")

SCHEMA_VERSION = 1


def save_state(path: str | Path, scheduler, adaptive) -> None:
    """Atomically write learned state (temp file + rename, so a crash mid-write
    cannot leave a half-parsed file behind)."""
    path = Path(path)
    payload = {
        "version": SCHEMA_VERSION,
        "scheduler": scheduler.state_dict(),
        "adaptive": adaptive.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, path)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_state(path: str | Path, scheduler, adaptive) -> bool:
    """Restore learned state. Returns False (and logs) on any problem."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text())
        if payload.get("version") != SCHEMA_VERSION:
            log.warning("ignoring state file with version %s", payload.get("version"))
            return False
        scheduler.load_state_dict(payload.get("scheduler", {}))
        adaptive.load_state_dict(payload.get("adaptive", {}))
        return True
    except Exception:
        log.exception("could not load state from %s; starting cold", path)
        return False
