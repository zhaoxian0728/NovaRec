"""Load YAML config, optionally merging an override file on top of default.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(override: str | None = None) -> dict:
    """Return config dict. `override` is a path like configs/dev_small.yaml."""
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    if override:
        cfg = _merge(cfg, yaml.safe_load(Path(override).read_text()))
    return cfg


def path(cfg: dict, key: str) -> Path:
    """Absolute path for cfg['paths'][key], created if missing."""
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p
