"""scripts/ranking/choose_variety.py on toy data (no real files, CPU).

The toy files of steps 1b to 3b are made once by the real scripts, then copied for each test. Toy lists
hold only 4 products, so the tests that need a real choice use a top 2 or lists of 100.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.ranking import choose_variety as cv
from scripts.ranking import compare_text_vectors as tv
from xgboost import XGBRanker

from novarec.config import ROOT, load_config
from novarec.eval.user_groups import choose_and_check_groups
from novarec.ranking.average import average_candidates
from novarec.ranking.text_clues import TextClues
from novarec.ranking.xgb_ranker import train_ranker
from novarec.v2_config import load_v2_config
from tests.ranking.test_compare_averaged_rankers import SEEDS, change_npz, nothing_found, step_2a
from tests.ranking.test_compare_list_lengths import version_1
from tests.ranking.test_compare_pair_methods import step_1b
from tests.ranking.test_compare_text_vectors import load_data, step_3a
from tests.ranking.test_rerank import random_lists
from tests.ranking.test_xgb_ranker import EXTRA, toy_table
from tests.retrieval import test_train_windows as toy
from tests.retrieval.test_check_candidate_mix import files

__all__ = ["step_1b", "step_2a", "step_3a", "version_1"]           # fixtures, used by name below
V1, FINAL, BEST, N = "version_1", "version_1_final", "avg_mix_4", 4
LAMBDAS = [0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
RUNS = [V1, FINAL, *(f"v2_mmr_{x}" for x in LAMBDAS)]
OFF = "v2_mmr_1.0"
NEW_FILES = {"reports/v2/variety.csv", "artifacts/v2/step5a/variety_choice.json"}


@pytest.fixture(scope="module")
def step_3b(step_3a):
    """Everything steps 1b to 3b save, plus the settings of step 5a."""
    root, cfg = step_3a
    v2 = yaml.safe_load((root / "v2.yaml").read_text())
    v2["v2"]["step5a"] = {"lambdas": LAMBDAS, "keep_ndcg": 0.98}
    (root / "v2.yaml").write_text(yaml.safe_dump(v2))
    tv.run(str(root / "interim"), str(root / "artifacts"), str(root / "reports" / "v2"), cfg=cfg,
           final_path=root / "final.yaml", v2_path=root / "v2.yaml", published=root / "published",
           expect_users=None)
    path = root / "artifacts" / "v2" / "step3b" / "text_vectors_choice.json"
    choice = json.loads(path.read_text())
    path.write_text(json.dumps({**choice, "pick": BEST}))          # on toy data any run may win
    return root, cfg


@pytest.fixture
def world(step_3b, tmp_path, monkeypatch):
    source, cfg = step_3b
    root = tmp_path / "w"
    shutil.copytree(source, root)
    monkeypatch.chdir(root)

    def go(k=10, **kw):
        if k != 10:                                                # the version 1 tables are for 10
            kw["published"] = None
        return cv.run("interim", "artifacts", cfg=dict(cfg, eval=dict(cfg["eval"], k_rank=k)), **{
            "final_path": root / "final.yaml", "v2_path": root / "v2.yaml",
            "published": root / "published", "expect_users": None, **kw})
    go.root, go.v2, go.base = root, root / "artifacts" / "v2", cfg
    go.old = go.v2 / "step3b"
    go.cfg = load_v2_config(cv.tw.load_final(root / "final.yaml", cfg), root / "v2.yaml")
    return go


def saved_rankers(world):
    out = []
    for s in SEEDS:
        out.append(XGBRanker())
        out[-1].load_model(world.old / f"ranker_mix_4_seed{s}.json")
    return out


# ---------------------------------------------------------------------- end to end
def test_writes_only_the_step_5a_files(world, capsys, monkeypatch):
    monkeypatch.setattr(XGBRanker, "fit", None)                    # nothing is ever trained
    monkeypatch.setattr("novarec.models.two_tower.TwoTower._train", None)
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world()
    text = capsys.readouterr().out
    after = files(world.root)
    assert {p: after[p] for p in before} == before                 # all older files unchanged
    assert files(*repo) == repo_before
    assert {p.relative_to(world.root).as_posix() for p in set(after) - set(before)} == NEW_FILES

    csv = pd.read_csv(world.root / "reports/v2/variety.csv")
    old = pd.read_csv(world.root / "reports/v2/text_vectors.csv")
    assert list(csv.columns) == list(old.columns) and list(csv["run"].unique()) == RUNS
    assert not csv.duplicated(["kind", "run", "against", "item_group", "metric"]).any()
    assert set(csv["user_group"]) == {"choose"} and csv["unstable"].all()       # toy: few users
    pairs = csv.loc[csv["kind"] == "difference", ["run", "against"]].drop_duplicates()
    assert set(map(tuple, pairs.to_numpy())) == {
        *((r, OFF) for r in RUNS[2:-1]), *((r, FINAL) for r in RUNS[2:])}
    for kind, more in (("result", set()), ("difference", {"diversity"})):
        t = csv[csv["kind"] == kind]
        assert set(t["metric"]) == {"Recall@10", "NDCG@10"} | more
        assert {"all", "cold", "longtail", "warm"} <= set(t["item_group"])

    # without MMR both versions keep the numbers of step 3b
    key = ["kind", "run", "item_group", "metric"]
    a, b = (t[t["kind"] != "difference"].set_index(key)["value"] for t in (csv, old))
    a = a.rename({OFF: BEST}, level="run")
    same = a.index[a.index.get_level_values("run").isin([V1, BEST])]
    assert len(same) > 20 and np.allclose(a.loc[same], b.loc[same], equal_nan=True)

    choice = json.loads((world.v2 / "step5a" / "variety_choice.json").read_text())
    assert choice == out["choice"] and choice["git_commit"] and choice["why"]
    assert choice["lambda"] in LAMBDAS and choice["pick"] == f"v2_mmr_{choice['lambda']}"
    assert [r["lam"] for r in choice["lambdas"]] == LAMBDAS
    assert choice["settings"]["step5a"] == {"lambdas": LAMBDAS, "keep_ndcg": 0.98}
    assert choice["people_with_another_list_in_safety_check"] == 0
    assert choice["trees"] == sum(m.best_iteration + 1 for m in saved_rankers(world))

    with np.load(world.old / f"top100_{BEST}.npz") as z:           # lambda 1.0 = the saved order
        assert np.array_equal(out["recs"][OFF][:, :100], z["recs"])
        for run in RUNS[2:]:                                       # and always the same products
            assert np.array_equal(np.sort(out["recs"][run]), np.sort(z["recs"]))
    assert text.count("users differ (allowed 2): PASS") == 7 and "FAIL" not in text
    summary = text[text.index("=== Summary in plain words"):]
    assert choice["lambda"] == 1.0 and "so no MMR" in summary      # all 4 products are in the top 10
    assert summary.count("- v2_mmr_") == summary.count("- version_1_final (") == 1
    assert "earlier steps used the same people" in summary
    assert "check group has to confirm the complete version 2 in step 5c" in summary
    assert "test window" not in text and "T2" not in text


def test_version_1_final_is_what_version_1_makes(world, tmp_path):
    """The same lists as version 1's own MMR script, for the same people."""
    rep = tmp_path / "rep"
    shutil.copytree(world.root / "published", rep)
    old = cv.rk.run("interim", "artifacts", world.base, final_path=world.root / "final.yaml",
                    reports=str(rep))
    out = world()
    row = pd.Index(old["user_ids"]).get_indexer(out["prep"]["user_ids"])
    assert (row >= 0).all()
    assert np.array_equal(out["recs"][FINAL], old["recs"]["C_mmr_0.85"][row])
    assert np.array_equal(out["recs"][V1], old["recs"]["B_ranker"][row])
    assert not np.array_equal(out["recs"][FINAL], out["recs"][V1])


def slow_mmr(score, vectors, lam, k):
    """MMR for one person, written out in plain Python."""
    low, high = min(score), max(score)
    score = [(s - low) / (high - low) if high > low else 0.0 for s in score]
    unit = [v / np.linalg.norm(v) for v in vectors.astype(np.float64)]
    chosen = []
    while len(chosen) < min(k, len(score)):
        value = {j: lam * score[j] - (1 - lam) * max((unit[j] @ unit[c] for c in chosen), default=0)
                 for j in range(len(score)) if j not in chosen}
        chosen.append(max(value, key=lambda j: (value[j], -j)))
    return chosen


def test_a_slow_one_person_calculation_gives_the_same_top_2(world):
    """Every person alone, by hand. It fails if scores and products of people or blocks get mixed."""
    out, data, rankers = world(k=2), load_data(world), saved_rankers(world)
    users, index = out["prep"]["user_ids"], data["common"]["item_index"]
    assert len(users) > world.cfg["v2"]["step1b"]["users_per_chunk"]            # more than one block
    clues = TextClues(np.load(world.v2 / "step3a" / "text_embeddings.npy"), data["inter"],
                      data["items"], window="T1", **data["common"])
    cooc = cv.cc.fit_cooccurrence(data, "T1", world.cfg)
    cands = pd.read_parquet(world.old / "candidates_mix_T1.parquet")
    changed = 0
    for j, u in enumerate(users):
        mine = cands[cands["user_id"] == u].reset_index(drop=True)
        t = cv.cc.t1_table(data, cooc, mine, N, False, lambda x: tv.add_text_clues(x, clues))
        each = [m.predict(t[list(tv.TEXT_COLS)]).astype(np.float64) for m in rankers]
        score = np.mean([(s - s.mean()) / s.std() if s.max() > s.min() else s * 0 for s in each],
                        axis=0)
        order = sorted(range(N), key=lambda i: (-score[i], t["rank"][i]))
        items = t["item_id"].map(index).to_numpy()[order]
        assert np.allclose(out["scores"][j, :N], score[order], atol=1e-5)
        for lam in LAMBDAS:
            top = slow_mmr(score[order], data["content"]["T1"][items], lam, 2)
            assert out["recs"][f"v2_mmr_{lam}"][j, :2].tolist() == items[top].tolist()
            changed += top != [0, 1]
    assert changed > 0


def test_numbers_and_pick_by_hand_for_a_top_2(world):
    out = world(k=2)
    t, recs, prep = out["table"], out["recs"], out["prep"]
    value = t[t["kind"] != "difference"].set_index(["kind", "run", "item_group", "metric"])["value"]
    content = np.load("artifacts/features/T1/content.npy").astype(np.float64)
    unit = content / np.linalg.norm(content, axis=1, keepdims=True)
    div = {r: np.array([1 - unit[a] @ unit[b] for a, b in recs[r][:, :2]]) for r in RUNS}
    ndcg = {}
    for r in RUNS:
        assert value[("top2", r, "all", "diversity")] == pytest.approx(div[r].mean())
        for g in ("all", "cold", "longtail", "warm"):
            hits = [i for row, target in zip(recs[r], prep["targets"]) for i in row[:2]
                    if i in target and g in ("all", prep["slice_of_item"][i])]
            assert value[("count", r, g, "correct_in_top2")] == len(hits)
        ndcg[r] = np.mean([sum((i in x) / np.log2(p + 2) for p, i in enumerate(row[:2]))
                           / sum(1 / np.log2(p + 2) for p in range(min(2, len(x))))
                           for row, x in zip(recs[r], prep["targets"])])
        assert value[("result", r, "all", "NDCG@2")] == pytest.approx(ndcg[r])
    d = t[(t["kind"] == "difference") & (t["metric"] == "diversity")].set_index(["run", "against"])
    assert len(d) == 11
    for (a, b), r in d.iterrows():
        assert r["value"] == pytest.approx((div[a] - div[b]).mean(), abs=1e-9)
        assert r["n_users"] == len(prep["user_ids"]) and r["ci_lo"] <= r["value"] <= r["ci_hi"]
    good = [x for x in LAMBDAS[:-1] if ndcg[f"v2_mmr_{x}"] >= 0.98 * ndcg[OFF]
            and d.loc[(f"v2_mmr_{x}", OFF), "ci_lo"] > 0]
    want = max(good, key=lambda x: div[f"v2_mmr_{x}"].mean()) if good else 1.0
    assert out["choice"]["lambda"] == want
    assert div["v2_mmr_0.7"].mean() > div[OFF].mean()              # MMR does something here


# ---------------------------------------------------------------------- no leakage
def test_later_events_change_no_score_and_no_list(world):
    data, vectors = load_data(world), np.load(world.v2 / "step3a" / "text_embeddings.npy")
    inter, cut = pd.read_parquet("interim/interactions.parquet"), toy.CUT["T1"]
    cands = pd.read_parquet(world.old / "candidates_mix_T1.parquet")
    users = list(cands["user_id"].unique())
    changed, late = inter.copy(), inter["ts"] >= cut
    changed.loc[late, "item_id"] = "i01"
    changed.loc[late, "label"] = 1
    changed = pd.concat([changed, pd.DataFrame({"user_id": users, "item_id": "i02", "ts": cut,
                                                "label": 1})], ignore_index=True)
    results = []
    for ev in (inter, changed):
        recs, scores = cv.score_mixed_lists(dict(data, inter=ev), world.cfg, vectors,
                                            saved_rankers(world), [(cands, users)])
        results.append((recs, scores, *(cv.with_mmr(recs, scores, data["content"]["T1"], x, 2, 0)
                                        for x in LAMBDAS)))
    assert late.any() and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(*results))

    early = inter.assign(item_id=inter["item_id"].where(late, "i03"))           # the test can fail
    recs, scores = cv.score_mixed_lists(dict(data, inter=early), world.cfg, vectors,
                                        saved_rankers(world), [(cands, users)])
    assert not np.array_equal(scores, results[0][1], equal_nan=True)


def answers(world, group=None):
    """Give people (default: everyone; "check": the check group) other correct products."""
    path = world.root / "interim" / "interactions.parquet"
    inter = pd.read_parquet(path)
    window = (inter["ts"] >= toy.CUT["T1"]) & (inter["ts"] < toy.CUT["T2"]) & (inter["label"] == 1)
    prior = inter.loc[(inter["ts"] < toy.CUT["T1"]) & (inter["label"] == 1), "user_id"]
    users = sorted(set(inter.loc[window, "user_id"]) & set(prior))
    choose, check = choose_and_check_groups(users, 0.5, world.base["seed"])
    mask = check if group == "check" else np.ones(len(users), dtype=bool)
    rows = inter.index[window & inter["user_id"].isin([u for u, c in zip(users, mask) if c])]
    for j in rows:
        mine = set(inter.loc[inter["user_id"] == inter.loc[j, "user_id"], "item_id"])
        inter.loc[j, "item_id"] = next(f"i{n:02d}" for n in range(20) if f"i{n:02d}" not in mine)
    assert len(rows) > 0
    inter.to_parquet(path)
    return [u for u, c in zip(users, choose) if c]


def test_other_correct_answers_change_the_results_but_no_list(world):
    first = world(k=2)
    assert answers(world) == first["prep"]["user_ids"]
    second = world(k=2)
    assert first["prep"]["targets"] != second["prep"]["targets"]
    assert not first["table"].equals(second["table"])
    assert np.array_equal(first["scores"], second["scores"], equal_nan=True)
    assert all(np.array_equal(first["recs"][r], second["recs"][r]) for r in RUNS)


def test_check_group_never_influences_any_output(world, capsys):
    """Give the check users other correct products in the input file: nothing shown may change."""
    first = world(published=None)
    text, saved = capsys.readouterr().out, files(world.root / "reports", world.root / "artifacts")
    assert answers(world, "check") == first["prep"]["user_ids"]
    world(published=None)
    assert capsys.readouterr().out == text
    assert files(world.root / "reports", world.root / "artifacts") == saved


# ---------------------------------------------------------------------- stops
def stops(world, capsys, message, before_a=False):
    before = files(world.root)
    with pytest.raises(SystemExit, match=message):
        world()
    assert files(world.root) == before and not (world.v2 / "step5a").exists()
    text = capsys.readouterr().out
    assert "=== C." not in text and "Paired difference" not in text
    assert not before_a or "=== A." not in text


def change_choice(world, **new):
    path = world.old / "text_vectors_choice.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **new}))


@pytest.mark.parametrize("what", ["missing", "empty", "cut off", "other clues"])
def test_stops_without_a_good_ranker(world, capsys, what):
    path, message = world.old / "ranker_mix_4_seed102.json", "seed102.json: missing or damaged"
    if what == "missing":
        path.unlink()
    elif what == "other clues":
        shutil.copy(world.v2 / "step1b" / "ranker_4.json", path)
        message = "seed102.json: it does not use the 18 clues"
    else:
        path.write_bytes(b"" if what == "empty" else path.read_bytes()[:2000])
    stops(world, capsys, f"(?s){message}.*Step 5a needs the files of step 3b exactly", before_a=True)


@pytest.mark.parametrize("what, message", [
    ("pick", "its pick is avg_text_4"), ("trees", "trees, but step 3b had 1"),
    ("settings", "other settings than configs/v2.yaml: step2b"), ("damaged", "missing or unreadable"),
    ("missing", "missing or unreadable")])
def test_stops_if_the_step_3b_choice_is_wrong(world, capsys, what, message):
    path = world.old / "text_vectors_choice.json"
    if what == "pick":
        change_choice(world, pick="avg_text_4")
    elif what == "trees":
        change_choice(world, trees={BEST: 1})
    elif what == "settings":
        change_choice(world, settings={**world.cfg["v2"], "step2b": {"ranker_seeds": [1, 2]}})
    elif what == "damaged":
        path.write_text(path.read_text()[:100])
    else:
        path.unlink()
    stops(world, capsys, message, before_a=True)


@pytest.mark.parametrize("what, message", [
    ("other order", "does not repeat the step 3b result, so MMR would start from another order"),
    ("other ids", "user ids do not match"), ("empty", "missing or unreadable"),
    ("missing", "missing or unreadable")])
def test_stops_if_the_saved_list_does_not_match(world, capsys, what, message):
    path = world.old / f"top100_{BEST}.npz"
    if what == "missing":
        path.unlink()
    elif what == "empty":
        path.write_bytes(b"")
    else:
        change_npz(path, nothing_found if what == "other order" else lambda i, r: (i[::-1], r))
    stops(world, capsys, message)


@pytest.mark.parametrize("what, message", [
    ("people", "it does not hold the people of the choose group"), ("ranks", "the ranks do not run"),
    ("products", "not in item_index.json"), ("empty", "missing or unreadable")])
def test_stops_if_the_mixed_lists_are_wrong(world, capsys, what, message):
    path = world.old / "candidates_mix_T1.parquet"
    t = pd.read_parquet(path)
    if what == "people":
        t = t.iloc[N:]
    elif what == "ranks":
        t["rank"] = t["rank"].to_numpy()[::-1]
    else:
        t.loc[0, "item_id"] = "unknown"
    t.to_parquet(path, index=False)
    if what == "empty":
        path.write_bytes(b"")
    stops(world, capsys, message)


def test_stops_if_version_1_scores_do_not_fit_its_order(world, capsys):
    path = world.root / "artifacts" / "ranked_T1.parquet"
    t = pd.read_parquet(path)
    t.assign(ranker_score=-t["ranker_score"]).to_parquet(path, index=False)
    stops(world, capsys, "do not fit the saved order")


def test_stops_before_loading_without_the_vectors(world, capsys):
    for name in ("npy", "json"):
        (world.v2 / "step3a" / f"text_embeddings.{name}").unlink()
    stops(world, capsys, "no saved text vectors.*Run step 3a first", before_a=True)


def test_a_small_difference_from_step_3b_is_allowed(world, capsys):
    prep = world()["prep"]

    def swap(ids, recs):                                           # two wrong products of one person
        for row, target in zip(recs, prep["targets"]):
            wrong = [j for j in range(N) if row[j] not in target]
            if len(wrong) >= 2:
                row[wrong[:2]] = row[wrong[:2]][::-1]
                return ids, recs
    change_npz(world.old / f"top100_{BEST}.npz", swap)
    out = world()
    assert "PASS (small differences only)" in capsys.readouterr().out
    assert out["choice"]["people_with_another_list_in_safety_check"] == 1


# ---------------------------------------------------------------------- saved rankers and MMR alone
@pytest.mark.parametrize("trees, stopped_early", [(300, True), (3, False)])
def test_a_saved_ranker_gives_exactly_the_same_scores(tmp_path, trees, stopped_early):
    cfg, table, rankers = load_config(), toy_table(), []
    cfg["ranker"]["params"] = dict(cfg["ranker"]["params"], n_estimators=trees)
    for seed in (1, 2):
        rankers.append(train_ranker(table, dict(cfg, seed=seed), feature_cols=EXTRA)[0])
    loaded = []
    for j, model in enumerate(rankers):
        built = model.get_booster().num_boosted_rounds()
        assert (built < trees and model.best_iteration + 1 < built) == stopped_early
        model.save_model(tmp_path / f"{j}.json")
        loaded.append(XGBRanker())
        loaded[-1].load_model(tmp_path / f"{j}.json")
        X = table[list(EXTRA)]
        assert np.array_equal(loaded[-1].predict(X), model.predict(X))
        assert loaded[-1].best_iteration == model.best_iteration
        if stopped_early:                                          # the later trees would change it
            assert not np.array_equal(model.predict(X), model.predict(X, iteration_range=(0, built)))
    pd.testing.assert_frame_equal(average_candidates(loaded, table, EXTRA),
                                  average_candidates(rankers, table, EXTRA), check_exact=True)


def test_mmr_on_lists_of_100(capsys):
    scores, recs, content = random_lists(n=60, m=100, n_items=400)
    assert np.array_equal(cv.with_mmr(recs, scores, content, 1.0, 10, 0), recs)
    for lam in LAMBDAS[:-1]:
        new = cv.with_mmr(recs, scores, content, lam, 10, 0)
        assert np.array_equal(np.sort(new), np.sort(recs)) and not np.array_equal(new, recs)
        for a, b in zip(new, recs):                                # the rest stays in ranker order
            top = set(a[:10])
            assert a[10:][a[10:] >= 0].tolist() == [i for i in b if i >= 0 and i not in top]
    assert "FAIL" not in capsys.readouterr().out


# ---------------------------------------------------------------------- decision rule
def rows(**given):
    """l70=(NDCG, diversity, lower CI limit) and so on. Without MMR: NDCG 0.01, diversity 0.55."""
    out = [{"lam": int(name[1:]) / 100, "ndcg": x, "diversity": d, "div_diff": d - 0.55,
            "div_ci_lo": lo, "div_ci_hi": d - 0.55 + 0.01} for name, (x, d, lo) in given.items()]
    return [*out, {"lam": 1.0, "ndcg": 0.01, "diversity": 0.55, "div_diff": 0.0, "div_ci_lo": 0.0,
                   "div_ci_hi": 0.0}]


GOOD, BETTER, NAN = (0.0099, 0.58, 0.02), (0.0099, 0.60, 0.04), np.nan


@pytest.mark.parametrize("given, pick, qualify", [
    ({}, 1.0, []),
    ({"l70": (0.0090, 0.65, 0.09), "l90": (0.0100, 0.55, -0.001)}, 1.0, []),    # none qualifies
    ({"l70": (0.0090, 0.65, 0.09), "l90": GOOD}, 0.9, [0.9]),                   # too much NDCG lost
    ({"l80": (0.0097999, 0.65, 0.09), "l90": GOOD}, 0.9, [0.9]),
    ({"l80": (0.0120, 0.57, -0.001), "l90": GOOD}, 0.9, [0.9]),                 # not clearly higher
    ({"l80": (0.0120, 0.57, 0.0)}, 1.0, []),                                    # 0 is not above 0
    ({"l80": BETTER, "l90": GOOD}, 0.8, [0.8, 0.9]),                            # highest diversity
    ({"l80": GOOD, "l90": BETTER}, 0.9, [0.8, 0.9]),                            # not the lowest lambda
    ({"l80": (0.0120, 0.58, 0.02), "l90": BETTER}, 0.9, [0.8, 0.9]),            # not the best NDCG
    ({"l80": (NAN, 0.60, 0.04)}, 1.0, []),                                      # a missing number
    ({"l80": (0.0099, NAN, 0.04), "l90": GOOD}, 0.9, [0.9]),
    ({"l80": (0.0099, 0.60, NAN), "l90": GOOD}, 0.9, [0.9]),
])
def test_decision_rule(given, pick, qualify):
    lam, out, why = cv.pick_lambda(rows(**given), 0.98, 10)
    assert lam == pick and [r["lam"] for r in out if r["qualifies"]] == qualify
    assert len(why) == len(given) + 1
    assert [w.split(":")[0] for w in why[:-1]] == [f"lambda {r['lam']}" for r in out[:-1]]
    assert sum("QUALIFIES" in w for w in why) == len(qualify)


def test_a_missing_upper_limit_or_reference_never_qualifies():
    r = rows(l80=BETTER)
    assert cv.pick_lambda(r, 0.98, 10)[0] == 0.8
    assert cv.pick_lambda([{**r[0], "div_ci_hi": NAN}, r[1]], 0.98, 10)[0] == 1.0
    assert cv.pick_lambda([{**r[0], "div_diff": NAN}, r[1]], 0.98, 10)[0] == 1.0
    assert cv.pick_lambda([r[0], {**r[1], "ndcg": NAN}], 0.98, 10)[0] == 1.0


def test_exactly_98_percent_is_enough():
    r = rows(l80=(0.98 * 0.01, 0.60, 0.04))
    assert cv.pick_lambda(r, 0.98, 10)[0] == 0.8


@pytest.mark.parametrize("hi, n_users, warns", [
    (-0.0001, 5000, True), (-0.0001, 900, True), (0.0, 5000, False), (0.001, 5000, False),
    (NAN, 5000, False)])
def test_cold_warning(hi, n_users, warns):
    d = pd.DataFrame([("v2_mmr_0.8", other, g, "NDCG@10", n_users, -0.001, -0.002, x)
                      for other, g, x in ((OFF, "cold", hi), (OFF, "all", -0.0001),
                                          (FINAL, "cold", -0.0001))],
                     columns=["run", "against", "item_group", "metric", "n_users", "value", "ci_lo",
                              "ci_hi"])
    text = cv.cold_warning(d, 0.8, 10)
    assert (text is not None) == warns and cv.cold_warning(d, 1.0, 10) is None
    assert not warns or ("UNSTABLE" in text) == (n_users < 1000)


# ---------------------------------------------------------------------- settings
def real_cfg():
    return load_v2_config(cv.tw.load_final())


def test_the_real_settings():
    cfg = real_cfg()
    assert cfg["v2"]["step5a"] == {"lambdas": LAMBDAS, "keep_ndcg": 0.98}       # fixed in advance
    assert cfg["rerank"]["mmr_lambda"] == 0.85 and cv.rk.KEEP == 0.98
    cv.check_settings(cfg)
    assert {k: v for k, v in cfg.items() if k != "v2"} == cv.tw.load_final()


@pytest.mark.parametrize("wrong, message", [
    ({"lambdas": [0.7, 0.9]}, "lambdas"), ({"lambdas": [0.7, 0.7, 1.0]}, "lambdas"),
    ({"lambdas": [0, 1.0]}, "lambdas"), ({"lambdas": [1.0, 1.1]}, "lambdas"),
    ({"lambdas": []}, "lambdas"), ({"keep_ndcg": 0}, "keep_ndcg"), ({"keep_ndcg": 1.1}, "keep_ndcg")])
def test_wrong_settings(wrong, message):
    cfg = real_cfg()
    cfg["v2"]["step5a"] |= wrong
    with pytest.raises(ValueError, match=message):
        cv.check_settings(cfg)


def test_no_test_window_option():
    opts = {o for a in cv.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--interim", "--artifacts", "--reports"}
    assert (cv.WINDOW, cv.CUT) == ("validation", "T1")
