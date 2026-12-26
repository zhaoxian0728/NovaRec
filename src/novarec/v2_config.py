"""Version 2 settings: configs/v2.yaml merged on top of the version 1 config."""
from __future__ import annotations

from pathlib import Path

import yaml

from novarec.config import ROOT, _merge

V2_YAML = ROOT / "configs" / "v2.yaml"


def load_v2_config(cfg: dict, v2_path: str | Path = V2_YAML) -> dict:
    """Return a new config with v2.yaml on top of `cfg`; `cfg` itself is not changed.

    cfg: the config with the final choices, as returned by train_windows.load_final(). It is
    passed in because the package must not import from scripts/.
    """
    return _merge(cfg, yaml.safe_load(Path(v2_path).read_text(encoding="utf-8")))
