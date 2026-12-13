"""Central configuration loader for Aegis.

Reads aegis.toml (stdlib tomllib, no dependency) merged over built-in defaults,
then lets OLLAMA_URL / ANALYST_MODEL environment variables override. Returns a
plain nested dict so it is trivial to test and pass around.
"""
from __future__ import annotations
import os
import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]

DEFAULTS = {
    "ollama": {"url": "http://localhost:11434", "analyst_model": "qwen3:8b"},
    "paths": {"bundle": "models/aegis_bundle.joblib",
              "live_bundle": "models/aegis_live_bundle.joblib",
              "kb": "kb"},
    "responder": {"block_conf": 0.80, "ratelimit_conf": 0.60, "escalate_after": 3,
                  "enforce": False, "allowlist": [], "ttl": 3600,
                  "state": "aegis_state.db", "offence_window": 86400},
    "sensor": {"eve": "/var/log/suricata/eve.json", "window": 300,
               "dedup_by": "src", "workers": 2},
    "metrics": {"enabled": True, "port": 9109},
    "dispatch": {"webhook": "", "token": ""},
    "control": {"enabled": False, "port": 9110, "token": ""},
}


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load(path=None):
    cfg = {k: dict(v) for k, v in DEFAULTS.items()}
    p = pathlib.Path(path) if path else ROOT / "aegis.toml"
    if p.exists():
        with open(p, "rb") as f:
            _merge(cfg, tomllib.load(f))
    if os.environ.get("OLLAMA_URL"):
        cfg["ollama"]["url"] = os.environ["OLLAMA_URL"]
    if os.environ.get("ANALYST_MODEL"):
        cfg["ollama"]["analyst_model"] = os.environ["ANALYST_MODEL"]
    return cfg

