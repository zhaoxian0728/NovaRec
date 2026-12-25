"""The real export_serving.export() + check_serving on the toy world of test_final_test.py.

The toy world (tests/evaluation/test_final_test.py) is built up to final_test.py --prepare, so it holds a
frozen Two-Tower, ranker, stage C lists and a manifest, like a real run. The export must
reproduce every frozen stage C list through the live pipeline and never touch artifacts/test/
or artifacts/final/.
"""
import hashlib
import importlib.util
import json
import zipfile

import pytest

from novarec.config import ROOT
from tests.evaluation.test_final_test import base_cfg, build_world, prepare, rehearse

SCRIPTS = ROOT / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / "serving" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


es = _load("export_serving")
cs = _load("check_serving")


def _hashes(d):
    return {str(p.relative_to(d)): hashlib.md5(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = tmp_path_factory.mktemp("export_world")
    build_world(root)
    rehearse(root)
    prepare(root)
    art = root / "artifacts"
    before = {d: _hashes(art / d) for d in ("test", "final")}
    out = es.export(str(root / "interim"), str(art), expect_catalog=None, cfg=base_cfg(),
                    final_path=root / "final.yaml", commit="toyA")
    return {"root": root, "art": art, "out": out, "before": before}


def test_export_writes_bundle_and_zip_without_touching_frozen_files(exported):
    art, out = exported["art"], exported["out"]
    for d in ("test", "final"):
        assert _hashes(art / d) == exported["before"][d], d
    settings = json.loads((out / "settings.json").read_text())
    assert settings["git_commit"] == "toyA" and settings["stage"] == "C_mmr_0.85"
    assert settings["use_rules"] is False and settings["k_retrieval"] == 100
    with zipfile.ZipFile(art / "serving_bundle.zip") as z:
        names = set(z.namelist())
    assert "serving/settings.json" in names and "serving/parity.json" in names


def test_live_pipeline_reproduces_every_frozen_stage_c_list(exported):
    r = cs.run_check(exported["out"], max_diff=0)
    assert r["ok"] and r["n_match"] == r["n"] > 0, r["diffs"][:3]


def test_export_refuses_an_empty_frozen_file(exported, tmp_path):
    import shutil
    root = tmp_path / "w"
    shutil.copytree(exported["root"], root)
    (root / "artifacts" / "test" / "ranker.json").write_bytes(b"")
    with pytest.raises(SystemExit, match="0 bytes"):
        es.export(str(root / "interim"), str(root / "artifacts"), expect_catalog=None,
                  cfg=base_cfg(), final_path=root / "final.yaml", commit="toyA")


def test_export_stops_on_wrong_catalog_size(exported, tmp_path):
    import shutil
    root = tmp_path / "w"
    shutil.copytree(exported["root"], root)
    with pytest.raises(SystemExit, match="300,656"):
        es.export(str(root / "interim"), str(root / "artifacts"), cfg=base_cfg(),
                  final_path=root / "final.yaml", commit="toyA")
