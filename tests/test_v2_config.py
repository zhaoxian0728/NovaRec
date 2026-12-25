from pathlib import Path

import novarec
from novarec.config import load_config
from novarec.v2_config import load_v2_config


def test_v2_settings_are_added_and_nothing_else_changes():
    base = load_config()
    cfg = load_v2_config(base)
    assert cfg["v2"]["list_sizes"] == [100, 200, 500]
    assert cfg["v2"]["knn_shares"] == [0.0, 0.25, 0.5]
    assert cfg["v2"]["step1b"] == {"list_sizes": [100, 200, 500], "users_per_chunk": 2000,
                                   "t0_recall_tol": 0.003}
    assert "v2" not in base                                        # the input is not changed
    assert {k: v for k, v in cfg.items() if k != "v2"} == base     # version 1 settings survive


def test_package_does_not_import_from_scripts():
    for p in Path(novarec.__file__).parent.rglob("*.py"):
        lines = p.read_text(encoding="utf-8").splitlines()
        assert not any(s.strip().startswith(("from scripts", "import scripts")) for s in lines), p
