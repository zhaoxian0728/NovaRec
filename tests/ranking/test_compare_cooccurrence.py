"""scripts/ranking/compare_cooccurrence.py on toy data (no real files, CPU).

The toy step 1b files are made once by the real step 1b script, then copied for each test.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.ranking import compare_cooccurrence as cc
from scripts.ranking import compare_list_lengths as cl
from scripts.ranking import compare_pair_methods as pm
from xgboost import XGBRanker

from novarec.config import ROOT
from novarec.eval.user_groups import choose_and_check_groups
from novarec.models.cooccurrence import COOC_COLS, CoOccurrence
from novarec.ranking.features import FEATURE_COLS
from novarec.v2_config import load_v2_config
from tests.ranking.test_compare_list_lengths import DOWN, NAN, SAME, SIZES, UP, version_1
from tests.ranking.test_compare_pair_methods import step_1b
from tests.retrieval import test_train_windows as toy
from tests.retrieval.test_check_candidate_mix import files

__all__ = ["step_1b", "version_1"]                                 # fixtures, used by name below
V1, TOPK, COOC = cc.VERSION_1, "topk_4", "cooc_4"
STEP_2A = "artifacts/v2/step2a"
SETTINGS = {"max_likes_per_user": 100, "shrink": 10, "users_per_block": 5,
            "ranker_seeds": [42, 43, 44], "min_better_seeds": 2, "mix_share": 0.25}


@pytest.fixture
def world(step_1b, tmp_path, monkeypatch):
    source, cfg = step_1b
    root = tmp_path / "w"
    shutil.copytree(source, root)
    monkeypatch.chdir(root)

    def settings(list_sizes=SIZES, **step2a):
        v2 = yaml.safe_load((source / "v2.yaml").read_text())
        v2["v2"] |= {"list_sizes": list_sizes, "step2a": {**SETTINGS, **step2a}}
        (root / "v2.yaml").write_text(yaml.safe_dump(v2))
    settings()

    def go(**kw):
        return cc.run("interim", "artifacts", cfg=cfg, **{
            "final_path": root / "final.yaml", "v2_path": root / "v2.yaml",
            "published": root / "published", "expect_users": None, **kw})
    go.root, go.cfg, go.settings = root, cfg, settings
    go.old = root / "artifacts" / "v2" / "step1b"
    return go


# ---------------------------------------------------------------------- end to end
def test_writes_only_the_step_2a_files(world, capsys):
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world()
    text = capsys.readouterr().out
    after = files(world.root)
    assert {p: after[p] for p in before} == before                 # all older files unchanged
    assert files(*repo) == repo_before
    new = {p.relative_to(world.root).as_posix() for p in set(after) - set(before)}
    assert new == {"reports/v2/cooccurrence.csv", "reports/v2/cooccurrence_seeds.csv",
                   "reports/v2/cooccurrence_source.csv", f"{STEP_2A}/cooccurrence_choice.json",
                   f"{STEP_2A}/ranker_cooc_4.json", f"{STEP_2A}/top100_cooc_4.npz"}

    csv = pd.read_csv(world.root / "reports/v2/cooccurrence.csv")
    old = pd.read_csv(world.root / "reports/v2/list_length.csv")
    assert list(csv.columns) == list(old.columns)
    assert not csv.duplicated(["kind", "run", "against", "item_group", "metric"]).any()
    assert list(csv["run"].unique()) == ["two_tower", V1, TOPK, COOC]
    assert set(csv["user_group"]) == {"choose"}
    pairs = csv.loc[csv["kind"] == "difference", ["run", "against"]].drop_duplicates()
    assert list(map(tuple, pairs.to_numpy())) == [(COOC, V1), (COOC, TOPK)]

    choice = json.loads((world.root / STEP_2A / "cooccurrence_choice.json").read_text())
    assert choice == out["choice"] and choice["git_commit"] and choice["pick"] in {TOPK, COOC}
    assert choice["features"] == [*FEATURE_COLS, *COOC_COLS] and choice["settings"]["step2a"]
    assert set(choice["feature_importance"]) == {*FEATURE_COLS, *COOC_COLS}
    assert [r["run"] for r in choice["holdout"]] == [TOPK, COOC]
    a, b = choice["holdout"]                                       # the same hold-out people
    assert (a["holdout_users"], a["two_tower"]) == (b["holdout_users"], b["two_tower"])
    model = XGBRanker()
    model.load_model(world.root / STEP_2A / "ranker_cooc_4.json")
    assert model.get_booster().feature_names == [*FEATURE_COLS, *COOC_COLS]
    with np.load(world.root / STEP_2A / "top100_cooc_4.npz") as z:
        assert z["user_ids"].tolist() == out["prep"]["user_ids"]
        assert np.array_equal(z["recs"], out["recs"][COOC][:, :100])
        for mine, tt in zip(z["recs"], out["tt"]):                 # same candidates, other order
            assert set(mine[mine >= 0]) == set(tt[:4])

    assert "Exactly the same list for all" in text and "=== Summary in plain words" in text
    assert "test window" not in text and "T2" not in text and "ContentKNN" not in text
    assert text.index("Do the clues carry a signal?") < text.index("=== C. Train and score")
    assert text.count("orth testing as a source\n") == 1


def test_topk_is_the_step_1b_list_and_seeds_match(world):
    out = world()
    with np.load(world.old / "top100_4.npz") as z:
        assert np.array_equal(z["recs"], out["recs"][TOPK][:, :100])
    seeds = pd.read_csv(world.root / "reports/v2/cooccurrence_seeds.csv")
    pd.testing.assert_frame_equal(seeds, out["seeds"])
    assert seeds["seed"].tolist() == [42, 43, 44]
    t = out["table"][out["table"]["kind"] == "result"]
    t = t.set_index(["run", "item_group", "metric"])["value"]
    for name, group in (("overall", "all"), ("cold", "cold")):     # the first seed = the two runs
        row = seeds.iloc[0]
        assert np.isclose(row[f"{name}_without"], t[(TOPK, group, "NDCG@10")], equal_nan=True)
        assert np.isclose(row[f"{name}_with"], t[(COOC, group, "NDCG@10")], equal_nan=True)
        assert np.allclose(seeds[f"{name}_diff"], seeds[f"{name}_with"] - seeds[f"{name}_without"],
                           equal_nan=True)


def test_each_pair_uses_one_seed_and_one_table(world, monkeypatch):
    calls, real = [], cc.train_ranker

    def spy(table, cfg, feature_cols):
        model, info = real(table, cfg, feature_cols=feature_cols)
        calls.append((cfg["seed"], len(feature_cols), cfg["ranker"]["params"],
                      info["holdout_user_ids"], model.get_params()["random_state"]))
        return model, info
    monkeypatch.setattr(cc, "train_ranker", spy)
    bootstrap, evaluate = [], cl.evaluate
    monkeypatch.setattr(cl, "evaluate", lambda *a, **kw: bootstrap.append(a[3]["seed"]) or
                        evaluate(*a, **kw))
    tables, build = [], cc.rr.validation_table
    monkeypatch.setattr(cc.rr, "validation_table", lambda *a: tables.append(1) or build(*a))
    world()
    assert [c[:2] for c in calls] == [(s, n) for s in (42, 43, 44) for n in (13, 16)]
    assert all(c[0] == c[4] and c[2] == world.cfg["ranker"]["params"] | cc.tw.load_final(
        world.root / "final.yaml", world.cfg)["ranker"]["params"] for c in calls)
    for old, new in zip(calls[::2], calls[1::2]):
        assert old[3] == new[3]                                    # the same hold-out people
    assert set(bootstrap) == {42}
    assert len(tables) == len(list((world.old / "candidates_T1").glob("part_*.parquet"))) > 1


def test_clues_use_the_right_cutoff_and_keep_the_old_columns(world, monkeypatch):
    seen, real = [], cc.add_clues

    def spy(table, model):
        old = table.copy()
        seen.append((old, real(table, model)))
        return seen[-1][1]
    monkeypatch.setattr(cc, "add_clues", spy)
    world()
    inter = pd.read_parquet("interim/interactions.parquet")
    items = pd.read_parquet("interim/items.parquet")
    index = json.loads((world.root / "artifacts/features/item_index.json").read_text())
    found = 0
    for j, (old, new) in enumerate(seen):
        w = "T1" if j else "T0"
        assert new.columns.tolist() == ["user_id", "item_id", *FEATURE_COLS, *COOC_COLS,
                                        *([] if j else ["y"])]
        pd.testing.assert_frame_equal(new[old.columns.tolist()], old, check_exact=True)
        assert new["rank"].max() == 4
        early = inter[inter["ts"] < toy.CUT[w]]                    # later events do not exist here
        model = CoOccurrence(100, 10, 2000).fit(early, items, cutoffs=toy.CUT, window=w,
                                                item_index=index)
        clues = model.features(old["user_id"], old["item_id"])
        pd.testing.assert_frame_equal(new[list(COOC_COLS)], clues, check_exact=True)
        found += (clues["cooc_people"] > 0).sum()
    assert len(seen) > 2 and found > 0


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


# ---------------------------------------------------------------------- part F
def test_source_numbers_match_a_hand_count(world):
    out = world()
    t = pd.read_csv(world.root / "reports/v2/cooccurrence_source.csv")
    assert not any("knn" in c.lower() for c in t.columns) and set(t["user_group"]) == {"choose"}
    assert out["extra"].shape[1] == max(SIZES)
    alone = t[(t["kind"] == "alone") & (t["item_group"] == "all")].set_index("list_size")
    total = 0
    for n in SIZES:
        found = missed = 0
        for mine, tt, target in zip(out["extra"], out["tt"], out["prep"]["targets"]):
            found += len(target & set(mine[:n]))
            missed += len((target & set(mine[:n])) - set(tt[:n]))
        assert alone.loc[n, "correct_found"] == found
        assert alone.loc[n, "correct_not_in_two_tower"] == missed
        total += found
    assert total > 0
    mix = t[t["kind"] == "mix"]
    assert sorted(set(zip(mix["list_size"], mix["cooc_share"]))) == [
        (n, s) for n in SIZES for s in (0.0, 0.25)]


@pytest.mark.parametrize("lo, says", [(0.001, "Worth"), (0.0, "Not worth"), (np.nan, "Not worth")])
def test_source_verdict(lo, says):
    rows = [("mix", n, s, g, 0.5) for n in (100, 200) for s in (0.0, 0.25) for g in ("all", "cold")]
    t = pd.DataFrame(rows, columns=["kind", "list_size", "cooc_share", "item_group", "diff_lo"])
    t.loc[(t["list_size"] == 100) & (t["cooc_share"] == 0.25) & (t["item_group"] == "all"),
          "diff_lo"] = lo                                          # only this row may count
    assert cc.source_verdict(t, 100) == f"{says} testing as a source"


def test_part_f_never_changes_the_pick(world, monkeypatch):
    first = world()["choice"]
    monkeypatch.setattr(cc, "source_verdict", lambda *a: "Worth testing as a source")
    second = world()["choice"]
    assert (first["pick"], first["why"]) == (second["pick"], second["why"])


# ---------------------------------------------------------------------- stops
def swap_two_wrong_products(world, prep):
    """Another order in the saved list of one person that changes no score."""
    path = world.old / "top100_4.npz"
    with np.load(path) as z:
        ids, recs = z["user_ids"], z["recs"].copy()
    for row, target in zip(recs, prep["targets"]):
        wrong = [j for j in range(4) if row[j] not in target]
        if len(wrong) >= 2:
            row[wrong[:2]] = row[wrong[:2]][::-1]
            break
    np.savez_compressed(path, user_ids=ids, recs=recs)


def test_a_small_difference_from_step_1b_is_allowed(world, capsys):
    prep = world()["prep"]
    swap_two_wrong_products(world, prep)
    capsys.readouterr()
    out = world()
    text = capsys.readouterr().out
    assert "1 of " in text and "PASS (small differences only)" in text
    assert out["choice"]["people_with_another_topk_list"] == 1


def test_stops_if_the_ranker_does_not_repeat_step_1b(world, capsys, monkeypatch):
    real = cc.rerank_candidates

    def upside_down(model, table, feature_cols):
        r = real(model, table, feature_cols=feature_cols)
        return r.assign(ranker_rank=r.groupby("user_id")["ranker_rank"].transform("max") + 1
                        - r["ranker_rank"])
    monkeypatch.setattr(cc, "rerank_candidates", upside_down)
    before = files(world.root)
    with pytest.raises(SystemExit, match="does not repeat the step 1b result"):
        world()
    assert files(world.root) == before and not (world.root / STEP_2A).exists()
    assert "=== D." not in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["part", "T0", "npz", "csv"])
def test_stops_if_a_step_1b_file_is_wrong(world, capsys, damage):
    path = {"part": world.old / "candidates_T1" / "part_000.parquet",
            "T0": world.old / "candidates_T0.parquet", "npz": world.old / "top100_4.npz",
            "csv": world.root / "reports" / "v2" / "list_length.csv"}[damage]
    if damage == "csv":
        t = pd.read_csv(path)
        t.loc[(t["kind"] == "result") & (t["run"] == "new_4"), "value"] += 0.0002
        t.to_csv(path, index=False)
    else:
        path.write_bytes(b"")
    before = files(world.root)
    with pytest.raises(SystemExit, match="Step 2a needs the files of step 1b"):
        world()
    assert files(world.root) == before and not (world.root / STEP_2A).exists()
    assert "=== B." not in capsys.readouterr().out


@pytest.mark.parametrize("wrong, message", [
    ({"ranker_seeds": [43, 42]}, "must start with seed"),
    ({"ranker_seeds": [42, 43, 43]}, "must not repeat"),
    ({"min_better_seeds": 4}, "between 1 and 3"), ({"min_better_seeds": 0}, "between 1 and 3"),
    ({"list_sizes": [4, 9]}, "at least 9"), ({"list_sizes": [6, 8]}, "must both contain 4")])
def test_wrong_settings(world, wrong, message):
    world.settings(**wrong)
    with pytest.raises(ValueError, match=message):
        world()


def test_the_real_settings():
    base = cc.tw.load_final()
    cfg = load_v2_config(base)
    assert cfg["v2"]["step2a"] == {
        "max_likes_per_user": 100, "shrink": 10, "users_per_block": 2000,
        "ranker_seeds": [42, 43, 44, 45, 46], "min_better_seeds": 4, "mix_share": 0.25}
    cc.check_settings(cfg)
    assert {k: v for k, v in cfg.items() if k != "v2"} == base


# ---------------------------------------------------------------------- signal
def test_signal_table():
    t = pd.DataFrame({"y": [1, 1, 0, 0, 0, 0], "cooc_people": [1.0, 0, 2, 0, 0, 0],
                      "cooc_strength": [0.5, 0, 0.1, 0, 0, 0], "cooc_last": [0.0] * 6})
    s = cc.signal_table(t.astype({c: np.float32 for c in COOC_COLS})).set_index("candidates")
    assert s["rows"].to_dict() == {"correct": 2, "wrong": 4}
    assert s["share_with_link"].to_dict() == {"correct": 0.5, "wrong": 0.25}
    assert s["mean_cooc_people"].to_dict() == {"correct": 0.5, "wrong": 0.5}
    assert np.allclose(s["mean_cooc_strength"], [0.25, 0.025]) and not s["mean_cooc_last"].any()


# ---------------------------------------------------------------------- decision rule
NEW, B = "cooc_100", "topk_100"
GOOD = [0.001, 0.002, 0.001, 0.003, -0.001]                        # 4 of 5 seeds are better


def decide(overall=None, cold=None, seeds=GOOD, min_better=4):
    rows = []
    for other in (V1, B):
        for g, (lo, hi) in (("all", (overall or {}).get(other, UP)),
                            ("cold", (cold or {}).get(other, SAME))):
            rows.append((NEW, other, g, "NDCG@10", (lo + hi) / 2, lo, hi))
            rows.append((NEW, other, g, "Recall@100", -0.5, -0.6, -0.4))   # must be ignored
    d = pd.DataFrame(rows, columns=["run", "against", "item_group", "metric", "value", "ci_lo",
                                    "ci_hi"])
    return cc.keep_new_clues(d, pd.DataFrame({"overall_diff": seeds}), min_better, 100, 10)


@pytest.mark.parametrize("case, pick", [
    ({}, NEW),                                                     # all true
    ({"overall": {V1: SAME}}, B),                                  # each condition failing alone
    ({"overall": {B: SAME}}, B),
    ({"cold": {V1: DOWN}}, B),
    ({"cold": {B: DOWN}}, B),
    ({"seeds": [0.001, 0.001, 0.001, -0.001, -0.001]}, B),
    ({"overall": {V1: (0.0, 0.002)}}, B),                          # 0 is not above 0
    ({"cold": {V1: (-0.002, 0.0)}}, NEW),                          # 0 in the CI: no clear drop
    ({"seeds": [0.001, 0.001, 0.001, 0.001, 0.0]}, NEW),
    ({"seeds": [0.001, 0.001, 0.001, 0.0, 0.0]}, B),               # equal is not better
    ({"seeds": [9.0, -0.001, -0.001, -0.001, -0.001]}, B),         # one great seed is not enough
    ({"overall": {V1: NAN}}, B),                                   # a missing number never passes
    ({"overall": {B: NAN}}, B),
    ({"cold": {V1: NAN}}, B),
    ({"cold": {B: NAN}}, B),
    ({"seeds": [0.001, 0.001, 0.001, np.nan, np.nan]}, B),
    ({"overall": {V1: DOWN, B: DOWN}, "cold": {V1: DOWN}, "seeds": [-0.001] * 5}, B),
])
def test_decision_rule(case, pick):
    got, why = decide(**case)
    assert got == pick and len(why) == 3
    assert ("stays." in why[-1]) == (pick == B)
    assert any("FAIL" in w for w in why) == (pick == B)


def test_no_test_window_option():
    opts = {o for a in cc.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--interim", "--artifacts", "--reports"}
    assert (cc.WINDOW, cc.CUT) == ("validation", "T1") and pm.WINDOW == "validation"
