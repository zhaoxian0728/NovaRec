"""scripts/ranking/compare_averaged_rankers.py on toy data (no real files, CPU).

The toy files of steps 1b and 2a are made once by the real scripts, then copied for each test.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.ranking import compare_averaged_rankers as av
from scripts.ranking import compare_cooccurrence as cc
from xgboost import XGBRanker

from novarec.config import ROOT
from novarec.eval.user_groups import choose_and_check_groups
from novarec.models.cooccurrence import COOC_COLS
from novarec.ranking.features import FEATURE_COLS
from novarec.v2_config import load_v2_config
from tests.ranking.test_compare_cooccurrence import SETTINGS
from tests.ranking.test_compare_list_lengths import DOWN, NAN, SAME, SIZES, UP, version_1
from tests.ranking.test_compare_pair_methods import step_1b
from tests.retrieval import test_train_windows as toy
from tests.retrieval.test_check_candidate_mix import files

__all__ = ["step_1b", "version_1"]                                 # fixtures, used by name below
V1, TOPK, COOC = av.VERSION_1, "topk_4", "cooc_4"
AVG_TOPK, AVG_COOC = "avg_topk_4", "avg_cooc_4"
SEEDS = [101, 102, 103]
STEP_2B = "artifacts/v2/step2b"


@pytest.fixture(scope="module")
def step_2a(step_1b):
    """Toy version 1 and step 1b files plus everything step 2a saves."""
    root, cfg = step_1b
    v2 = yaml.safe_load((root / "v2.yaml").read_text())
    v2["v2"] |= {"list_sizes": SIZES, "step2a": SETTINGS, "step2b": {"ranker_seeds": SEEDS}}
    (root / "v2.yaml").write_text(yaml.safe_dump(v2))
    cc.run(str(root / "interim"), str(root / "artifacts"), str(root / "reports" / "v2"), cfg=cfg,
           final_path=root / "final.yaml", v2_path=root / "v2.yaml", published=root / "published",
           expect_users=None)
    return root, cfg


@pytest.fixture
def world(step_2a, tmp_path, monkeypatch):
    source, cfg = step_2a
    root = tmp_path / "w"
    shutil.copytree(source, root)
    monkeypatch.chdir(root)

    def go(**kw):
        return av.run("interim", "artifacts", cfg=cfg, **{
            "final_path": root / "final.yaml", "v2_path": root / "v2.yaml",
            "published": root / "published", "expect_users": None, **kw})
    go.root, go.cfg = root, cfg
    go.topk = root / "artifacts" / "v2" / "step1b" / "top100_4.npz"
    go.cooc = root / "artifacts" / "v2" / "step2a" / "top100_cooc_4.npz"
    return go


# ---------------------------------------------------------------------- end to end
def test_writes_only_the_step_2b_files(world, capsys, monkeypatch):
    trained, train = [], cc.train_ranker

    def spy(table, cfg, feature_cols):
        model, info = train(table, cfg, feature_cols=feature_cols)
        trained.append((cfg["seed"], len(feature_cols), info["holdout_user_ids"], id(table)))
        return model, info
    monkeypatch.setattr(cc, "train_ranker", spy)
    tables, build = [], cc.rr.validation_table
    monkeypatch.setattr(cc.rr, "validation_table", lambda *a: tables.append(1) or build(*a))
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world()
    text = capsys.readouterr().out
    after = files(world.root)
    assert {p: after[p] for p in before} == before                 # all older files unchanged
    assert files(*repo) == repo_before
    new = {p.relative_to(world.root).as_posix() for p in set(after) - set(before)}
    assert new == {
        "reports/v2/averaged_rankers.csv", "reports/v2/averaged_rankers_seeds.csv",
        f"{STEP_2B}/averaged_rankers_choice.json", f"{STEP_2B}/top100_avg_topk_4.npz",
        f"{STEP_2B}/top100_avg_cooc_4.npz",
        *(f"{STEP_2B}/ranker_{r}_seed{s}.json" for r in (TOPK, COOC) for s in SEEDS)}

    # training: pairs with one seed, one table and the same hold-out people; T1 tables built once
    assert [t[:2] for t in trained] == [(s, m) for s in (42, *SEEDS) for m in (13, 16)]
    assert len({t[3] for t in trained}) == 1
    assert all(a[2] == b[2] for a, b in zip(trained[::2], trained[1::2]))
    assert len(tables) == len(list((world.topk.parent / "candidates_T1").glob("part_*.parquet"))) > 1

    # the main table: same layout as step 2a, and the old runs keep their numbers
    csv = pd.read_csv(world.root / "reports/v2/averaged_rankers.csv")
    old = pd.read_csv(world.root / "reports/v2/cooccurrence.csv")
    assert list(csv.columns) == list(old.columns)
    assert not csv.duplicated(["kind", "run", "against", "item_group", "metric"]).any()
    assert list(csv["run"].unique()) == ["two_tower", V1, TOPK, COOC, AVG_TOPK, AVG_COOC]
    assert set(csv["user_group"]) == {"choose"}
    pairs = csv.loc[csv["kind"] == "difference", ["run", "against"]].drop_duplicates()
    assert list(map(tuple, pairs.to_numpy())) == [
        (AVG_COOC, AVG_TOPK), (AVG_COOC, V1), (AVG_TOPK, V1), (AVG_COOC, TOPK), (AVG_TOPK, TOPK)]
    key = ["kind", "run", "item_group", "metric"]
    a, b = (t[t["kind"] != "difference"].set_index(key)["value"] for t in (csv, old))
    assert len(b) > 0 and np.allclose(a.loc[b.index], b, equal_nan=True)

    # one row per seed, then the average and the standard deviation
    seeds = pd.read_csv(world.root / "reports/v2/averaged_rankers_seeds.csv")
    assert seeds["seed"].tolist() == [*map(str, SEEDS), "average", "std"]
    each = seeds.iloc[:3].drop(columns="seed")
    assert np.allclose(seeds.iloc[3, 1:].astype(float), each.mean(), equal_nan=True)
    assert np.allclose(seeds.iloc[4, 1:].astype(float), each.std(ddof=1), equal_nan=True)
    assert np.allclose(each["overall_diff"], each["overall_with"] - each["overall_without"])
    better = int((each["overall_diff"] > 0).sum())
    assert f"for {better} of 3 seeds." in text

    choice = json.loads((world.root / STEP_2B / "averaged_rankers_choice.json").read_text())
    assert choice == out["choice"] and choice["git_commit"] and choice["why"]
    assert choice["pick"] in {TOPK, AVG_TOPK, AVG_COOC}
    assert choice["settings"]["step2b"] == {"ranker_seeds": SEEDS}
    assert choice["seeds_where_clues_helped"] == better
    assert choice["features"] == {AVG_TOPK: [*FEATURE_COLS], AVG_COOC: [*FEATURE_COLS, *COOC_COLS]}
    assert choice["people_with_another_list_in_safety_check"] == {TOPK: 0, COOC: 0}
    for run, cols in ((TOPK, FEATURE_COLS), (COOC, (*FEATURE_COLS, *COOC_COLS))):
        total = 0
        for s in SEEDS:
            model = XGBRanker()
            model.load_model(world.root / STEP_2B / f"ranker_{run}_seed{s}.json")
            assert model.get_booster().feature_names == list(cols)
            total += model.best_iteration + 1
            assert choice["trees_per_seed"][f"avg_{run}"][str(s)] == model.best_iteration + 1
        assert choice["trees"][f"avg_{run}"] == total
        assert f"avg_{run}: {total:,} trees in 3 rankers." in text
        with np.load(world.root / STEP_2B / f"top100_avg_{run}.npz") as z:
            assert z["user_ids"].tolist() == out["prep"]["user_ids"]
            assert np.array_equal(z["recs"], out["recs"][f"avg_{run}"][:, :100])
            for mine, tt in zip(z["recs"], out["tt"]):             # same candidates, other order
                assert set(mine[mine >= 0]) == set(tt[:4])

    assert text.count("Exactly the same list for all") == 2
    assert "Information only, not part of the rule" in text and "against topk_4, overall" in text
    summary = text[text.index("=== Summary in plain words"):]
    assert "second look at the same people" in summary and "check group has to confirm" in summary
    assert "test window" not in text and "T2" not in text


def test_trees_used_are_the_trees_of_a_score(world):
    """Asking XGBoost for exactly that many trees gives the normal score; one less does not."""
    world()
    model = XGBRanker()
    model.load_model(world.root / STEP_2B / f"ranker_{TOPK}_seed101.json")
    n = av.trees_used(model)
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 13)) * 5, columns=list(FEATURE_COLS))
    assert np.array_equal(model.predict(X), model.predict(X, iteration_range=(0, n)))
    assert n <= model.get_booster().num_boosted_rounds()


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


# ---------------------------------------------------------------------- stops
def change_npz(path, fn):
    with np.load(path) as z:
        ids, recs = fn(z["user_ids"], z["recs"].copy())
    np.savez_compressed(path, user_ids=ids, recs=recs)


def nothing_found(ids, recs):
    return ids, np.full_like(recs, -1)


def stops(world, capsys, message):
    before = files(world.root)
    with pytest.raises(SystemExit, match=message):
        world()
    assert files(world.root) == before and not (world.root / STEP_2B).exists()
    text = capsys.readouterr().out
    assert "=== D." not in text and "Paired difference" not in text
    return text


def test_stops_if_the_cooc_ranker_does_not_repeat_step_2a(world, capsys):
    change_npz(world.cooc, nothing_found)
    text = stops(world, capsys, "cooc_4 ranker does not repeat the step 2a result")
    assert "against the list step 2a saved" in text


def test_stops_if_the_topk_ranker_does_not_repeat_step_1b(world, capsys):
    change_npz(world.topk, nothing_found)                          # and the table that goes with it
    path = world.root / "reports" / "v2" / "list_length.csv"
    t = pd.read_csv(path)
    t.loc[(t["kind"] == "result") & (t["run"] == "new_4"), "value"] = 0.0
    t.to_csv(path, index=False)
    stops(world, capsys, "topk_4 ranker does not repeat the step 1b result")


@pytest.mark.parametrize("what, message", [
    ("other ids", "user ids do not match"), ("empty", "missing or unreadable"),
    ("missing", "missing or unreadable"), ("step 1b", "missing or unreadable")])
def test_stops_before_training_if_a_saved_file_is_wrong(world, capsys, what, message):
    if what == "other ids":
        change_npz(world.cooc, lambda ids, recs: (ids[::-1], recs))
    elif what == "missing":
        world.cooc.unlink()
    else:
        (world.cooc if what == "empty" else world.topk).write_bytes(b"")
    needs = "step 1b" if what == "step 1b" else "steps 1b and 2a"
    text = stops(world, capsys, f"(?s){message}.*Step 2b needs the files of {needs} exactly")
    assert "=== B." not in text


def test_a_small_difference_from_step_2a_is_allowed(world, capsys):
    prep = world()["prep"]

    def swap(ids, recs):                                           # two wrong products of one person
        for row, target in zip(recs, prep["targets"]):
            wrong = [j for j in range(4) if row[j] not in target]
            if len(wrong) >= 2:
                row[wrong[:2]] = row[wrong[:2]][::-1]
                return ids, recs
    change_npz(world.cooc, swap)
    out = world()
    assert "PASS (small differences only)" in capsys.readouterr().out
    assert out["choice"]["people_with_another_list_in_safety_check"] == {TOPK: 0, COOC: 1}


# ---------------------------------------------------------------------- settings
def real_cfg():
    return load_v2_config(av.tw.load_final())


def test_the_real_settings():
    cfg = real_cfg()
    assert cfg["v2"]["step2b"] == {"ranker_seeds": list(range(101, 111))}        # fixed in advance
    av.check_settings(cfg)
    assert {k: v for k, v in cfg.items() if k != "v2"} == av.tw.load_final()


@pytest.mark.parametrize("seeds", [[], [101], [101, 101], [42, 101], [101, 46]])
def test_wrong_seeds(seeds):
    cfg = real_cfg()
    cfg["v2"]["step2b"]["ranker_seeds"] = seeds
    with pytest.raises(ValueError, match="step2b.ranker_seeds"):
        av.check_settings(cfg)


# ---------------------------------------------------------------------- decision rule
NEW, OLD, ONE = "avg_cooc_100", "avg_topk_100", "topk_100"
NEW_V1, NEW_OLD, OLD_V1 = (NEW, V1), (NEW, OLD), (OLD, V1)
ALL_UP = {NEW_V1: UP, NEW_OLD: UP, OLD_V1: UP}


def diffs(overall, cold=None):
    """(run, against) -> CI of the overall difference; the CIs are SAME unless given."""
    rows = []
    for a, b in av.pairs_to_compare(100):
        for g, (lo, hi) in (("all", overall.get((a, b), SAME)),
                            ("cold", (cold or {}).get((a, b), SAME))):
            rows.append((a, b, g, "NDCG@10", (lo + hi) / 2, lo, hi))
            rows.append((a, b, g, "Recall@100", 0.5, 0.4, 0.6))        # must be ignored
    return pd.DataFrame(rows, columns=["run", "against", "item_group", "metric", "value", "ci_lo",
                                       "ci_hi"])


@pytest.mark.parametrize("overall, cold, pick", [
    (ALL_UP, {}, NEW),                                             # the clues win
    ({NEW_V1: UP, NEW_OLD: UP}, {}, NEW),                          # avg_topk itself need not pass
    ({NEW_V1: UP, OLD_V1: UP}, {}, OLD),                           # only averaging wins
    ({OLD_V1: UP}, {}, OLD),
    ({NEW_OLD: UP, OLD_V1: UP}, {}, OLD),
    ({}, {}, ONE),                                                 # nothing wins
    ({NEW_V1: UP}, {}, ONE),                                       # better than one of the two only
    ({NEW_OLD: UP}, {}, ONE),
    ({NEW_V1: DOWN, NEW_OLD: DOWN, OLD_V1: DOWN}, {}, ONE),
    ({(NEW, ONE): UP, (OLD, ONE): UP}, {}, ONE),                   # topk_100 is not part of the rule
    (ALL_UP, {(NEW, ONE): DOWN, (OLD, ONE): DOWN}, NEW),
    (ALL_UP, {NEW_V1: DOWN}, OLD),                                 # a clear cold drop
    (ALL_UP, {NEW_OLD: DOWN}, OLD),
    (ALL_UP, {OLD_V1: DOWN}, NEW),
    (ALL_UP, {NEW_V1: DOWN, OLD_V1: DOWN}, ONE),
    (ALL_UP, {NEW_V1: (-0.002, 0.0)}, NEW),                        # 0 in the CI: no clear drop
    ({**ALL_UP, NEW_V1: (0.0, 0.002)}, {}, OLD),                   # 0 is not above 0
    ({**ALL_UP, NEW_OLD: (0.0, 0.002)}, {}, OLD),
    ({OLD_V1: (0.0, 0.002)}, {}, ONE),
    ({**ALL_UP, NEW_V1: NAN}, {}, OLD),                            # a missing number never passes
    ({**ALL_UP, NEW_OLD: NAN}, {}, OLD),
    ({OLD_V1: NAN}, {}, ONE),
    (ALL_UP, {NEW_V1: NAN}, OLD),
    (ALL_UP, {NEW_OLD: NAN}, OLD),
    ({OLD_V1: UP}, {OLD_V1: NAN}, ONE),
])
def test_decision_rule(overall, cold, pick):
    got, why = av.pick_average(diffs(overall, cold), 100, 10)
    assert got == pick and len(why) == 3
    assert why[0].startswith(f"{NEW}: ") and why[1].startswith(f"{OLD}: ")
    assert ("PASS" in why[0]) == (pick == NEW)
    assert pick != OLD or "PASS" in why[1]
    assert pick != ONE or "PASS" not in why[1]


def test_the_single_ranker_is_shown_but_only_as_information():
    lines = av.against_single(diffs({(NEW, ONE): UP}, {(OLD, ONE): DOWN}), 100, 10)
    assert lines[0].startswith(f"{NEW} against {ONE}, overall") and "is clearly higher" in lines[0]
    assert lines[1].startswith(f"{OLD} against {ONE}, overall") and "is clearly lower" in lines[1]


def test_no_test_window_option():
    opts = {o for a in av.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--interim", "--artifacts", "--reports"}
    assert (av.WINDOW, av.CUT) == ("validation", "T1")
