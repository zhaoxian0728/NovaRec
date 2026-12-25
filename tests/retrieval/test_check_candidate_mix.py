"""scripts/retrieval/check_candidate_mix.py on toy data (no real files, CPU, tiny network)."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.retrieval import check_candidate_mix as cm

from novarec.config import ROOT
from novarec.eval.user_groups import choose_and_check_groups
from tests.retrieval import test_train_windows as toy

SIZES = [4, 6, 8]
SKIP = {"tuning_csv": None, "expect_users": None, "expect_hits": None, "expect_knn": None}


def files(*folders):
    """path -> hash of every file below the folders."""
    return {p: hashlib.md5(p.read_bytes()).hexdigest() for f in folders
            for p in sorted(f.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Toy version 1 files, with a readable artifacts/final/two_tower_T1.pt."""
    cfg, interim, art, final_path = toy.setup(tmp_path)
    cfg["eval"] = dict(cfg["eval"], k_retrieval=SIZES[0])
    cfg["ranker"] = dict(cfg["ranker"], n_candidates=SIZES[0])
    (art / "final").mkdir()
    ckpt = (art / "tuning" / toy.RUN / "two_tower_T1.pt").read_bytes()
    (art / "final" / "two_tower_T1.pt").write_bytes(ckpt)
    v2 = tmp_path / "v2.yaml"
    v2.write_text(yaml.safe_dump({"v2": {
        "artifacts_subdir": "v2", "reports_dir": "reports/v2", "choose_frac": 0.5,
        "list_sizes": SIZES, "knn_shares": [0.0, 0.25, 0.5], "min_all_recall_ratio": 0.95}}))
    monkeypatch.chdir(tmp_path)

    def go(**kw):
        return cm.run(str(interim), str(art), cfg=cfg, final_path=final_path, v2_path=v2,
                      **{**SKIP, **kw})
    go.root, go.art, go.interim = tmp_path, art, interim
    return go


def outputs(root):
    return [root / "reports" / "v2" / "candidate_mix.csv",
            root / "artifacts" / "v2" / "candidate_mix_choice.json"]


# ---------------------------------------------------------------------- end to end
def test_writes_only_the_v2_files(world, capsys):
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world()
    text = capsys.readouterr().out
    after = files(world.root)
    assert {p: after[p] for p in before} == before                 # version 1 files unchanged
    assert set(after) - set(before) == set(outputs(world.root))
    assert files(*repo) == repo_before

    csv, choice = pd.read_csv(outputs(world.root)[0]), json.loads(
        outputs(world.root)[1].read_text())
    assert not csv.duplicated(["list_size", "knn_share", "item_group"]).any()
    assert set(csv["item_group"]) == {"all", "cold", "longtail", "warm", "no_positive_history"}
    assert len(csv) == 3 * 3 * 5
    assert set(csv["user_group"]) == {"choose"}
    alone = csv[csv["knn_share"] == 0]
    assert (alone["diff"].dropna() == 0).all() and (alone["correct_not_in_two_tower"] == 0).all()
    all_items = csv[csv["item_group"] == "all"]
    assert (all_items["correct_found"] >= all_items["users_with_hit"]).all()
    assert set(choice["knn_share"]) == {"6", "8"}                  # not version 1's size
    assert choice["settings"]["list_sizes"] == SIZES and choice["git_commit"]
    assert choice["two_tower_checkpoint"] == "final/two_tower_T1.pt"
    assert out["choice"] == choice
    assert "does NOT yet prove" in text and "test window" not in text


def test_counts_match_a_hand_count(world, monkeypatch):
    """correct_found and correct_not_in_two_tower, recomputed from the lists themselves."""
    seen = {}
    real = cm.score_mixes
    monkeypatch.setattr(cm, "score_mixes", lambda tt, knn, prep, cfg: seen.update(
        tt=tt, knn=knn, prep=prep) or real(tt, knn, prep, cfg))
    t = world()["table"].set_index(["list_size", "knn_share", "item_group"])
    for n in SIZES:
        found = extra = 0
        merged = cm.merge_lists(seen["tt"], seen["knn"], n, 0.5)
        for row, alone, target in zip(merged, seen["tt"][:, :n], seen["prep"]["targets"]):
            found += sum(i in row for i in target)
            extra += sum(i in row and i not in alone for i in target)
        assert t.loc[(n, 0.5, "all"), "correct_found"] == found > 0
        assert t.loc[(n, 0.5, "all"), "correct_not_in_two_tower"] == extra


def test_check_group_never_influences_any_output(world, monkeypatch, capsys):
    """Give the check users completely different correct answers: nothing shown may change."""
    first = world()
    text = capsys.readouterr().out
    saved = [p.read_bytes() for p in outputs(world.root)]
    real, changed = cm.rp.prepare_window, []

    def other_answers(*a, **kw):
        prep = real(*a, **kw)
        _, check = choose_and_check_groups(prep["user_ids"], 0.5, 42)
        n_items = len(prep["cold_mask"])
        prep["targets"] = [set(range(n_items)) - t if c else t
                           for t, c in zip(prep["targets"], check)]
        changed.append(int(check.sum()))
        return prep
    monkeypatch.setattr(cm.rp, "prepare_window", other_answers)
    second = world()
    assert changed[0] > 0
    assert capsys.readouterr().out == text
    assert [p.read_bytes() for p in outputs(world.root)] == saved
    assert first["table"].equals(second["table"])


def test_events_after_t2_change_nothing(world):
    first = world()["table"]
    path = world.interim / "interactions.parquet"
    inter = pd.read_parquet(path)
    late = inter["ts"] >= toy.CUT["T2"]
    assert late.any()
    inter.loc[late, "label"] = 1 - inter.loc[late, "label"]
    inter.to_parquet(path)
    assert world()["table"].equals(first)


# ---------------------------------------------------------------------- checkpoint
@pytest.mark.parametrize("damage", ["missing", "damaged"])
def test_fallback_checkpoint(world, capsys, damage):
    p = world.art / "final" / "two_tower_T1.pt"
    if damage == "missing":
        p.unlink()
    else:
        p.write_bytes(b"half a file")
    out = world()
    assert "missing or unreadable" in capsys.readouterr().out
    assert out["choice"]["two_tower_checkpoint"] == f"tuning/{toy.RUN}/two_tower_T1.pt"
    assert p.exists() == (damage == "damaged")                     # never repaired or written


def test_no_readable_checkpoint_stops(world):
    (world.art / "final" / "two_tower_T1.pt").unlink()
    (world.art / "tuning" / toy.RUN / "two_tower_T1.pt").write_bytes(b"")
    with pytest.raises(SystemExit, match="STOP"):
        world()


# ---------------------------------------------------------------------- safety checks
@pytest.fixture
def actual(world, monkeypatch, capsys):
    """The toy run's own numbers, read through check_values."""
    got, real = {}, cm.check_values
    monkeypatch.setattr(cm, "check_values", lambda title, exp, act, tol: got.update(act))
    world(expect_users=0, expect_hits={4: 0, 8: 0}, expect_knn={"all": 0.0, "cold": 0.0})
    monkeypatch.setattr(cm, "check_values", real)
    for p in outputs(world.root):
        p.unlink()
    capsys.readouterr()
    return got


def test_checks_inside_the_tolerance_pass(world, actual, capsys):
    world(expect_users=actual["users"],
          expect_hits={4: actual[4] + cm.HITS_TOL, 8: actual[8] - cm.HITS_TOL},
          expect_knn={"all": actual["all"] + 0.0004, "cold": actual["cold"] - 0.0004})
    text = capsys.readouterr().out
    assert text.count("PASS\n") >= 3 and "TOO FAR" not in text
    assert f"4: expected {actual[4] + 10}, actual {actual[4]}, difference -10  ok" in text
    assert (f"cold: expected {actual['cold'] - 0.0004:.6f}, actual {actual['cold']:.6f}, "
            f"difference +0.000400  ok") in text
    assert all(p.exists() for p in outputs(world.root))


@pytest.mark.parametrize("which", ["users", "hits", "knn_all", "knn_cold"])
def test_checks_outside_the_tolerance_stop_and_save_nothing(world, actual, capsys, which):
    kw = {"users": {"expect_users": actual["users"] + 1},
          "hits": {"expect_hits": {4: actual[4], 8: actual[8] + cm.HITS_TOL + 1}},
          "knn_all": {"expect_knn": {"all": actual["all"] + 0.0006}},
          "knn_cold": {"expect_knn": {"all": actual["all"], "cold": actual["cold"] - 0.0006}}}
    before = files(world.root)
    with pytest.raises(SystemExit, match="STOP"):
        world(**kw[which])
    text = capsys.readouterr().out
    assert "TOO FAR" in text and "difference" in text              # numbers shown before stopping
    assert "=== List of" not in text                               # no new number was printed
    assert files(world.root) == before


def test_tuning_table_check_is_used(world, monkeypatch):
    calls = []
    monkeypatch.setattr(cm.tw, "check_t1", lambda res, path, run: calls.append((path.name, run)))
    world(tuning_csv="val_tuning.csv")
    assert calls == [("val_tuning.csv", toy.RUN)]


def test_published_numbers_and_tolerances():
    """The constants match the version 1 tables, and the tolerances are the agreed ones."""
    r = pd.read_csv(ROOT / "reports" / "candidate_report.csv")
    r = r[r["window"] == "T1"].set_index("measure")["value"]
    assert cm.EXPECTED_HITS == {k: r[f"users_with_hit@{k}"] for k in (100, 200, 500)}
    assert cm.EXPECTED_USERS == r["users"]
    v = pd.read_csv(ROOT / "reports" / "val_two_tower.csv")
    v = v[v["model"] == "ContentKNN"].set_index("slice")["Recall@100"]
    assert cm.EXPECTED_KNN == {s: round(v[s], 4) for s in ("all", "cold")}
    assert (cm.HITS_TOL, cm.KNN_TOL) == (10, 0.0005)


# ---------------------------------------------------------------------- decision rule
def table(mixes, base_all=0.10):
    """mixes: share -> (all-item recall, lower CI end of the cold difference)."""
    rows = [(200, 0.0, "all", base_all, 0.0), (200, 0.0, "cold", 0.01, 0.0)]
    for share, (recall, cold_lo) in mixes.items():
        rows += [(200, share, "all", recall, -1.0), (200, share, "cold", 0.02, cold_lo)]
    t = pd.DataFrame(rows, columns=["list_size", "knn_share", "item_group", "recall", "diff_lo"])
    return t.assign(diff=t["diff_lo"] + 0.01, diff_hi=t["diff_lo"] + 0.02)


@pytest.mark.parametrize("mixes, pick", [
    ({0.25: (0.099, 0.001), 0.5: (0.097, 0.005)}, 0.25),           # both pass: best all-item recall
    ({0.25: (0.097, 0.001), 0.5: (0.099, 0.001)}, 0.5),
    ({0.25: (0.099, -0.001), 0.5: (0.096, 0.005)}, 0.5),           # 25% fails on cold
    ({0.25: (0.096, 0.001), 0.5: (0.094, 0.005)}, 0.25),           # 50% fails on all-item recall
    ({0.25: (0.099, 0.0), 0.5: (0.094, 0.005)}, 0.0),              # none passes (0 is not above 0)
    ({0.25: (0.097, 0.001), 0.5: (0.097, 0.001)}, 0.25),           # tie: smaller share
    ({0.25: (0.099, np.nan)}, 0.0),                                # no cold users: cannot pass
])
def test_decision_rule(mixes, pick):
    share, why = cm.pick_share(table(mixes), 200, 0.95)
    assert share == pick and len(why) == len(mixes)
    assert sum("PASS" in w for w in why) >= (pick > 0)


def test_no_test_window_option():
    opts = {o for a in cm.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--interim", "--artifacts", "--reports"}
    assert cm.WINDOW == "validation" and cm.CUT == "T1"
