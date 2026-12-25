"""scripts/ranking/compare_pair_methods.py on toy data (no real files, CPU).

The toy step 1b files are made once by the real step 1b script, then copied for each test.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.ranking import compare_list_lengths as cl
from scripts.ranking import compare_pair_methods as pm
from xgboost import XGBRanker

from novarec.config import ROOT, load_config
from novarec.eval.user_groups import choose_and_check_groups
from novarec.v2_config import load_v2_config
from tests.ranking.test_compare_list_lengths import DOWN, NAN, SAME, SIZES, UP, version_1
from tests.retrieval import test_train_windows as toy
from tests.retrieval.test_check_candidate_mix import files

__all__ = ["version_1"]                                            # a fixture, used by name below
V1, BLOCK = pm.VERSION_1, 6
MEAN = {"lambdarank_pair_method": "mean", "lambdarank_num_pair_per_sample": 4}
STEP_1C = "artifacts/v2/step1c"
RESULTS = {"reports/v2/pair_methods.csv", "reports/v2/pair_methods_holdout.csv",
           f"{STEP_1C}/pair_method_choice.json"}


@pytest.fixture(scope="module")
def step_1b(version_1):
    """Toy version 1 files plus everything step 1b saves."""
    root, cfg = version_1
    (root / "v2.yaml").write_text(yaml.safe_dump({"v2": {
        "artifacts_subdir": "v2", "reports_dir": "reports/v2", "choose_frac": 0.5,
        "step1b": {"list_sizes": SIZES, "users_per_chunk": BLOCK, "t0_recall_tol": 0.003},
        "step1c": {"list_sizes": SIZES, "ranker_params": MEAN}}}))
    pub = root / "published"
    cl.run(str(root / "interim"), str(root / "artifacts"), str(root / "reports" / "v2"), cfg=cfg,
           final_path=root / "final.yaml", v2_path=root / "v2.yaml", published=pub,
           tuning_csv=pub / "val_tuning.csv", expect_users=None, expect_hits=None)
    return root, cfg


@pytest.fixture
def world(step_1b, tmp_path, monkeypatch):
    source, cfg = step_1b
    root = tmp_path / "w"
    shutil.copytree(source, root)
    monkeypatch.chdir(root)

    def go(**kw):
        return pm.run("interim", "artifacts", cfg=cfg, **{
            "final_path": root / "final.yaml", "v2_path": root / "v2.yaml",
            "published": root / "published", "expect_users": None, **kw})
    go.root, go.cfg, go.old = root, cfg, root / "artifacts" / "v2" / "step1b"
    go.csv = root / "reports" / "v2" / "list_length.csv"
    return go


# ---------------------------------------------------------------------- end to end
def test_writes_only_the_step_1c_files(world, capsys):
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world()
    text = capsys.readouterr().out
    after = files(world.root)
    assert {p: after[p] for p in before} == before                 # version 1 and step 1b unchanged
    assert files(*repo) == repo_before
    new = {p.relative_to(world.root).as_posix() for p in set(after) - set(before)}
    assert new == RESULTS | {f"{STEP_1C}/{name}" for n in SIZES
                             for name in (f"ranker_mean_{n}.json", f"top100_mean_{n}.npz")}

    csv, old = pd.read_csv(world.root / "reports/v2/pair_methods.csv"), pd.read_csv(world.csv)
    assert list(csv.columns) == list(old.columns)
    assert not csv.duplicated(["kind", "run", "against", "item_group", "metric"]).any()
    runs = ["two_tower", V1, *(f"{m}_{n}" for m in ("topk", "mean") for n in SIZES)]
    assert list(csv["run"].unique()) == runs and set(csv["user_group"]) == {"choose"}
    pairs = csv.loc[csv["kind"] == "difference", ["run", "against"]].drop_duplicates()
    assert list(map(tuple, pairs.to_numpy())) == pm.pairs_to_compare(SIZES)
    assert set(csv.loc[csv["kind"] == "count", "run"]) == set(runs)

    # version 1 and the topk runs keep the numbers of step 1b
    kinds = ["result", "count", "top10"]
    key = ["kind", "run", "item_group", "metric"]
    a = csv[csv["kind"].isin(kinds)].set_index(key)["value"]
    b = old[old["kind"].isin(kinds)].assign(run=old["run"].str.replace("new_", "topk_"))
    b = b.set_index(key)["value"]
    assert len(b) > 0 and np.allclose(a.loc[b.index], b, equal_nan=True)

    choice = json.loads((world.root / STEP_1C / "pair_method_choice.json").read_text())
    assert choice == out["choice"] and choice["git_commit"] and choice["xgboost_version"]
    assert choice["pick"] in {"topk_4", *(f"mean_{n}" for n in SIZES)}
    assert set(choice["feature_importance"]) == {f"mean_{n}" for n in SIZES}
    assert "=== Summary in plain words" in text and "test window" not in text and "T2" not in text
    for n in SIZES:
        with np.load(world.root / STEP_1C / f"top100_mean_{n}.npz") as z:
            assert z["user_ids"].tolist() == out["prep"]["user_ids"]
            assert np.array_equal(z["recs"], out["recs"][f"mean_{n}"][:, :100])
            two_tower = out["recs"]["two_tower"]
            for mine, tt in zip(z["recs"], two_tower):             # same candidates, other order
                assert set(mine[mine >= 0]) == set(tt[:n])


def test_holdout_table(world, capsys):
    out = world()
    text, h = capsys.readouterr().out, out["holdout"]
    assert list(zip(h["list_size"], h["pair_method"])) == [(n, m) for n in SIZES
                                                           for m in ("topk", "mean")]
    for _, g in h.groupby("list_size"):                            # the same people and candidates
        assert (g[["train_users", "holdout_users", "holdout_two_tower"]].nunique() == 1).all()
    old = json.loads((world.old / "list_length_choice.json").read_text())["training"]
    topk = h[h["pair_method"] == "topk"].set_index("list_size")
    for n in SIZES:                                                # the same ranker as in step 1b
        assert topk.loc[n, "best_iteration"] == topk.loc[n, "step1b_best_iteration"]
        assert topk.loc[n, "best_iteration"] == old[str(n)]["best_iteration"]
        assert topk.loc[n, "holdout_users"] == old[str(n)]["holdout_users"]
    saved = pd.read_csv(world.root / "reports/v2/pair_methods_holdout.csv")
    pd.testing.assert_frame_equal(saved, h, check_dtype=False)
    assert "How to read it" in text and "UNSTABLE" in text
    assert text.index("=== NDCG@10 on the rankers' own hold-out") < text.index("=== C. Score T1")


def test_only_mean_rankers_are_scored_on_t1(world, monkeypatch):
    methods, real = [], cl.score_in_blocks
    monkeypatch.setattr(cl, "score_in_blocks", lambda model, *a: methods.append(
        pm.pair_settings(model)["lambdarank_pair_method"]) or real(model, *a))
    world()
    assert methods == ["mean"] * len(SIZES)


def test_missing_step_1b_iterations_are_no_problem(world, capsys):
    (world.old / "list_length_choice.json").unlink()
    world()
    assert "no saved value" in capsys.readouterr().out


def test_check_group_never_influences_any_output(world, capsys):
    """Give the check users other correct products in the input file: nothing shown may change."""
    first = world(published=None)
    text, saved = capsys.readouterr().out, files(world.root / "reports", world.root / "artifacts")

    path = world.root / "interim" / "interactions.parquet"
    inter = pd.read_parquet(path)
    window = (inter["ts"] >= toy.CUT["T1"]) & (inter["ts"] < toy.CUT["T2"]) & (inter["label"] == 1)
    prior = inter.loc[(inter["ts"] < toy.CUT["T1"]) & (inter["label"] == 1), "user_id"]
    users = sorted(set(inter.loc[window, "user_id"]) & set(prior))
    choose, check = choose_and_check_groups(users, 0.5, world.cfg["seed"])
    assert [u for u, c in zip(users, choose) if c] == first["prep"]["user_ids"]
    rows = inter.index[window & inter["user_id"].isin([u for u, c in zip(users, check) if c])]
    for j in rows:
        mine = set(inter.loc[inter["user_id"] == inter.loc[j, "user_id"], "item_id"])
        inter.loc[j, "item_id"] = next(f"i{n:02d}" for n in range(20) if f"i{n:02d}" not in mine)
    assert len(rows) > 0
    inter.to_parquet(path)

    world(published=None)
    assert capsys.readouterr().out == text
    assert files(world.root / "reports", world.root / "artifacts") == saved


# ---------------------------------------------------------------------- settings
def test_pair_settings_reach_xgboost(world):
    world()
    for n in SIZES:
        model = XGBRanker()
        model.load_model(world.root / STEP_1C / f"ranker_mean_{n}.json")
        used = pm.pair_settings(model)
        assert used["lambdarank_pair_method"] == "mean"
        assert used["lambdarank_num_pair_per_sample"] == "4"
        old = XGBRanker()                                          # step 1b: XGBoost's default
        old.load_model(world.old / f"ranker_{n}.json")
        assert pm.pair_settings(old)["lambdarank_pair_method"] == "topk"


def test_only_the_pair_settings_change():
    base = pm.tw.load_final()
    cfg = load_v2_config(base)
    assert cfg["v2"]["step1c"] == {"list_sizes": [100, 200, 500], "ranker_params": MEAN}
    before = json.dumps(cfg)
    mean = pm.with_mean_pairs(cfg)
    assert json.dumps(cfg) == before                               # the input is not changed
    assert mean["ranker"]["params"] == {**base["ranker"]["params"], **MEAN}
    assert {k: v for k, v in mean.items() if k != "ranker"} == {k: v for k, v in cfg.items()
                                                                if k != "ranker"}
    for version_1_cfg in (load_config(), base):
        assert not set(MEAN) & set(version_1_cfg["ranker"]["params"])


def test_stops_if_xgboost_uses_another_method(world):
    text = (world.root / "v2.yaml").read_text().replace("method: mean", "method: topk")
    (world.root / "v2.yaml").write_text(text)
    with pytest.raises(SystemExit, match="'mean' was expected"):
        world()


@pytest.mark.parametrize("sizes", [[6, 8], [4, 7]])
def test_list_sizes_must_come_from_step_1b(world, sizes):
    v2 = yaml.safe_load((world.root / "v2.yaml").read_text())
    v2["v2"]["step1c"]["list_sizes"] = sizes
    (world.root / "v2.yaml").write_text(yaml.safe_dump(v2))
    with pytest.raises(ValueError, match="step1c.list_sizes"):
        world()


# ---------------------------------------------------------------------- stops
def change(path, fn):
    df = pd.read_parquet(path)
    fn(df).to_parquet(path, index=False)


def damage(world, what):
    parts = sorted((world.old / "candidates_T1").glob("part_*.parquet"))
    assert len(parts) > 1
    top = world.old / "top100_6.npz"
    if what == "missing part":
        parts[-1].unlink()
    elif what == "damaged part":
        parts[0].write_bytes(parts[0].read_bytes()[:200])
    elif what == "extra part":
        shutil.copy(parts[0], parts[0].with_name("part_099.parquet"))
    elif what == "parts in the wrong order":
        a, b = parts[0].read_bytes(), parts[1].read_bytes()
        parts[0].write_bytes(b)
        parts[1].write_bytes(a)
    elif what == "people in the wrong order":
        change(parts[0], lambda d: d.sort_values(["user_id", "rank"], ascending=[False, True]))
    elif what == "gap in the ranks":
        change(parts[0], lambda d: d.assign(rank=d["rank"].where(d["rank"] != 3, 30)))
    elif what == "unknown product":
        change(parts[0], lambda d: d.assign(item_id=d["item_id"].where(d["rank"] != 3, "nope")))
    elif what == "missing T0":
        (world.old / "candidates_T0.parquet").unlink()
    elif what == "short T0 lists":
        change(world.old / "candidates_T0.parquet", lambda d: d[d["rank"] <= 4])
    elif what == "missing npz":
        top.unlink()
    elif what == "damaged npz":
        top.write_bytes(b"half a file")
    elif what == "empty npz":
        top.write_bytes(b"")
    elif what in ("other user ids", "other scores"):
        with np.load(top) as z:
            ids, recs = z["user_ids"], z["recs"]
        if what == "other user ids":
            ids = ids[::-1]
        else:
            recs = np.full_like(recs, -1)
        np.savez_compressed(top, user_ids=ids, recs=recs)
    elif what == "no csv":
        world.csv.unlink()
    else:
        t = pd.read_csv(world.csv)
        t.loc[(t["kind"] == "result") & (t["run"] == "new_8") & (t["item_group"] == "all")
              & (t["metric"] == "Recall@10"), "value"] += 0.0002
        t.to_csv(world.csv, index=False)


@pytest.mark.parametrize("what, message", [
    ("missing part", "missing or unreadable"), ("damaged part", "missing or unreadable"),
    ("extra part", "part_099"), ("parts in the wrong order", "expected people"),
    ("people in the wrong order", "expected people"), ("gap in the ranks", "ranks do not run"),
    ("unknown product", "item_index"), ("missing T0", "missing or unreadable"),
    ("short T0 lists", "ranks do not run"), ("missing npz", "missing or unreadable"),
    ("damaged npz", "missing or unreadable"), ("empty npz", "missing or unreadable"),
    ("other user ids", "user ids do not match"), ("other scores", "topk_6 NDCG@10"),
    ("no csv", "not found"), ("other csv", "topk_8 Recall@10 do not match")])
def test_stops_before_any_result(world, capsys, what, message):
    damage(world, what)
    before = files(world.root)
    with pytest.raises(SystemExit, match=message):
        world()
    assert files(world.root) == before and not (world.root / STEP_1C).exists()
    assert "=== B." not in capsys.readouterr().out


def test_the_saved_copy_of_the_csv_is_used_first(world, capsys):
    """After a new Colab session only artifacts/v2/reports/ exists."""
    copy = world.root / "artifacts" / "v2" / "reports" / "list_length.csv"
    copy.parent.mkdir()
    shutil.move(world.csv, copy)
    world()
    assert str(copy.relative_to(world.root)) in capsys.readouterr().out


# ---------------------------------------------------------------------- decision rule
N = [100, 200, 500]
V, B = V1, "topk_100"


def diffs(overall, cold=None):
    """(run, against) -> CI of the overall difference; the cold CI is SAME unless given."""
    rows = []
    for a, b in pm.pairs_to_compare(N):
        for g, (lo, hi) in (("all", overall.get((a, b), SAME)),
                            ("cold", (cold or {}).get((a, b), SAME))):
            rows.append((a, b, g, "NDCG@10", (lo + hi) / 2, lo, hi))
            rows.append((a, b, g, "Recall@100", 0.5, 0.4, 0.6))        # must be ignored
    return pd.DataFrame(rows, columns=["run", "against", "item_group", "metric", "value", "ci_lo",
                                       "ci_hi"])


def beats(*sizes):
    return {(f"mean_{n}", other): UP for n in sizes for other in (V, B)}


def test_the_compared_pairs():
    assert set(pm.pairs_to_compare(N)) == {
        *((f"mean_{n}", other) for n in N for other in (V, B, f"topk_{n}")),
        ("mean_200", "mean_100"), ("mean_500", "mean_100"), ("mean_500", "mean_200")}
    assert len(pm.pairs_to_compare(N)) == 11


@pytest.mark.parametrize("overall, cold, pick", [
    ({}, {}, B),                                                   # none passes
    (beats(100), {}, "mean_100"),                                  # only one passes
    (beats(200), {}, "mean_200"),
    (beats(500), {}, "mean_500"),
    ({**beats(500), ("mean_500", "mean_200"): DOWN}, {}, "mean_500"),  # 200 failed: not compared
    (beats(100, 200, 500), {}, "mean_100"),                        # no longer one clearly better
    ({**beats(100, 200, 500), ("mean_200", "mean_100"): UP}, {}, "mean_200"),
    ({**beats(100, 200, 500), ("mean_500", "mean_100"): UP}, {}, "mean_500"),
    ({**beats(100, 200, 500), ("mean_200", "mean_100"): UP, ("mean_500", "mean_100"): UP}, {},
     "mean_200"),                                                  # 500 must beat the current pick
    ({**beats(100, 200, 500), ("mean_200", "mean_100"): UP, ("mean_500", "mean_200"): UP}, {},
     "mean_500"),
    ({("mean_200", V): UP}, {}, B),                                # better than one baseline only
    ({("mean_200", B): UP}, {}, B),
    (beats(200), {("mean_200", V): DOWN}, B),                      # clear cold drop
    (beats(200), {("mean_200", B): DOWN}, B),
    ({**beats(100, 200), ("mean_200", "mean_100"): UP}, {("mean_200", V): DOWN}, "mean_100"),
    (beats(200), {("mean_200", V): (-0.002, 0.0)}, "mean_200"),    # 0 in the CI: no clear drop
    ({**beats(200), ("mean_200", V): (0.0, 0.002)}, {}, B),        # 0 is not above 0
    ({**beats(100, 200), ("mean_200", "mean_100"): (0.0, 0.002)}, {}, "mean_100"),
    (beats(200), {("mean_200", V): NAN}, B),                       # a missing number cannot pass
    ({**beats(200), ("mean_200", B): NAN}, {}, B),
    ({("mean_500", "topk_500"): UP}, {}, B),                       # beating topk_500 is not enough
])
def test_decision_rule(overall, cold, pick):
    got, why = pm.pick_run(diffs(overall, cold), N, 10)
    assert got == pick
    assert all(any(w.startswith(f"mean_{n}: ") for w in why) for n in N)
    assert ("version 1 recipe" in why[-1]) == (pick == B)


# ---------------------------------------------------------------------- hold-out in plain words
@pytest.mark.parametrize("ranker, t1, says", [
    (0.10, DOWN, "The way it trains is the problem. On T1 it clearly loses."),
    (0.10, UP, "The way it trains is the problem. On T1 it clearly wins."),
    (0.20, DOWN, "The way it trains is the problem"),              # a tie is not a win
    (0.30, DOWN, "did not last over time"),
    (0.30, SAME, "on T1 it is not clearly different"),
    (0.30, UP, "on T1 it clearly wins"),
])
def test_explain(ranker, t1, says):
    text = pm.explain({"pair_method": "topk", "list_size": 500, "holdout_two_tower": 0.20,
                       "holdout_ranker": ranker, "t1_diff": sum(t1) / 2, "t1_diff_lo": t1[0],
                       "t1_diff_hi": t1[1]})
    assert text.startswith("- topk_500 ") and says in text
    assert ("did not last" in text) == (says == "did not last over time")


def test_no_test_window_option():
    opts = {o for a in pm.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--interim", "--artifacts", "--reports"}
    assert (pm.WINDOW, pm.CUT) == ("validation", "T1")
