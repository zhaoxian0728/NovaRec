"""scripts/retrieval/check_weaker_likes.py on toy data (no real files, CPU, tiny network).

The toy files of steps 1b and 3a are made once by the real scripts, then copied for each test.
"""
import json
import re
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.retrieval import check_text_embeddings as ct
from scripts.retrieval import check_weaker_likes as wl

from novarec.config import ROOT
from novarec.data.weaker_likes import weaker_likes
from novarec.eval.evaluate import evaluate
from novarec.eval.user_groups import choose_and_check_groups
from novarec.models.content_knn import ContentKNN
from novarec.models.two_tower import TwoTower
from novarec.v2_config import load_v2_config
from tests.data.test_text_embeddings import FakeModel
from tests.ranking.test_compare_list_lengths import DOWN, NAN, SAME, SIZES, UP, version_1
from tests.ranking.test_compare_pair_methods import step_1b
from tests.retrieval import test_train_windows as toy
from tests.retrieval.test_check_candidate_mix import files
from tests.retrieval.test_check_text_embeddings import SETTINGS as STEP_3A_SETTINGS

__all__ = ["step_1b", "version_1"]                                 # fixtures, used by name below
LIKES, UNV, BOTH = wl.LIKES_ONLY, wl.PLUS_UNVERIFIED, wl.PLUS_BOTH
SEEDS, WEIGHTS = [201, 202, 203], {"unverified": 0.5, "three_star": 0.25}
STEP = "artifacts/v2/step4b"
MODELS = [(v, s) for s in SEEDS for v in (LIKES, UNV, BOTH)]
LISTS = {f"{STEP}/lists_{v}_seed{s}.npz" for v, s in MODELS}
RESULTS = {"reports/v2/weaker_likes.csv", "reports/v2/weaker_likes_seeds.csv",
           f"{STEP}/weaker_likes_choice.json"}
NOT_LIKED = [(5, False), (3, True), (3, False), (4, False), (1, True), (np.nan, False)]


@pytest.fixture(scope="module")
def step_3a(step_1b):
    """Everything steps 1b and 3a save, with ratings in the reviews. `label` stays as it is."""
    root, cfg = step_1b
    path = root / "interim" / "interactions.parquet"
    inter = pd.read_parquet(path)
    ratings = pd.DataFrame({"rating": 5.0, "verified": True}, index=inter.index)
    for j, row in enumerate(inter.index[inter["label"] == 0]):
        ratings.loc[row, ["rating", "verified"]] = NOT_LIKED[j % len(NOT_LIKED)]
    inter.assign(rating=ratings["rating"].astype("float32"),
                 verified=ratings["verified"].astype(bool)).to_parquet(path)
    items = pd.read_parquet(root / "interim" / "items.parquet")
    items = items.assign(title=[f"word{j % 7} number{j}" for j in range(len(items))], features="",
                         description="")
    items.to_parquet(root / "interim" / "items.parquet")
    v2 = yaml.safe_load((root / "v2.yaml").read_text())
    v2["v2"] |= {"list_sizes": SIZES, "step3a": STEP_3A_SETTINGS, "step3b": {"text_share": 0.25},
                 "step4b": {"weights": WEIGHTS, "two_tower_seeds": SEEDS}}
    (root / "v2.yaml").write_text(yaml.safe_dump(v2))
    ct.run(str(root / "interim"), str(root / "artifacts"), str(root / "reports" / "v2"), cfg=cfg,
           final_path=root / "final.yaml", v2_path=root / "v2.yaml", published=root / "published",
           expect_users=None, expect_knn=None, load_model=FakeModel())
    return root, cfg


@pytest.fixture
def world(step_3a, tmp_path, monkeypatch):
    source, cfg = step_3a
    root = tmp_path / "w"
    shutil.copytree(source, root)
    monkeypatch.chdir(root)
    trained, real = [], wl.train_one

    def spy(data, extra, cfg, seed, prep, width):
        trained.append((seed, len(extra)))
        return real(data, extra, cfg, seed, prep, width)
    monkeypatch.setattr(wl, "train_one", spy)

    def go(**kw):
        trained.clear()
        return wl.run("interim", "artifacts", cfg=cfg, **{
            "final_path": root / "final.yaml", "v2_path": root / "v2.yaml",
            "published": root / "published", "expect_users": None, "expect_counts": None, **kw})
    go.root, go.trained, go.step, go.base = root, trained, root / STEP, cfg
    go.cfg = load_v2_config(wl.tw.load_final(root / "final.yaml", cfg), root / "v2.yaml")
    return go


def load_data(world):
    inter, items, cutoffs, index, feats = wl.cl.rm.load_inputs("interim", "artifacts")
    return {"inter": inter[inter["ts"] < cutoffs["T2"]], "items": items,
            "content": {"T1": np.load(f"{feats}/T1/content.npy")},
            "common": {"cutoffs": cutoffs, "item_index": index, "seed": world.cfg["seed"],
                       "features_dir": feats}}


def without_minutes(text):
    return re.sub(r"in [\d.]+ minutes", "in X minutes", text)


# ---------------------------------------------------------------------- end to end
def test_writes_only_the_step_4b_files(world, capsys):
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world()
    text = capsys.readouterr().out
    after = files(world.root)
    assert {p: after[p] for p in before} == before                 # all older files unchanged
    assert files(*repo) == repo_before
    new = {p.relative_to(world.root).as_posix() for p in set(after) - set(before)}
    assert new == LISTS | RESULTS and not any(p.endswith((".pt", ".tmp")) for p in new)

    # the weaker likes are really used, one seed at a time
    data = load_data(world)
    weak = weaker_likes(data["inter"], data["items"], toy.CUT["T1"], WEIGHTS)
    n_unv, n_three = ((weak["kind"] == k).sum() for k in ("unverified", "three_star"))
    assert n_unv > 0 and n_three > 0
    assert world.trained == [(s, n) for s in SEEDS for n in (0, n_unv, n_unv + n_three)]

    csv = pd.read_csv(world.root / "reports/v2/weaker_likes.csv")
    assert list(csv.columns) == wl.TABLE_COLS and set(csv["user_group"]) == {"choose"}
    assert not csv.duplicated(["kind", "list", "run", "against", "item_group", "metric"]).any()
    mixed, tower = (csv[(csv["list"] == x) & (csv["kind"] != "count")] for x in ("mixed", "two_tower"))
    assert set(mixed["metric"]) == {"Recall@100"}
    assert set(tower["metric"]) == {"Recall@100", "Recall@10", "NDCG@10"}
    for t in (mixed, tower):
        assert {"all", "cold", "longtail", "warm"} <= set(t["item_group"])
        pairs = t.loc[t["kind"] == "difference", ["run", "against"]].drop_duplicates()
        assert list(map(tuple, pairs.to_numpy())) == [(UNV, LIKES), (BOTH, LIKES), (BOTH, UNV)]
    assert set(tower["run"]) == {LIKES, UNV, BOTH, "version_1"} and set(mixed["run"]) == {LIKES, UNV,
                                                                                         BOTH}

    # everything again by hand, from the saved files
    prep, value = out["prep"], csv[csv["kind"] != "difference"]    # differences repeat the keys below
    value = value.set_index(["kind", "list", "run", "item_group", "metric"])["value"]
    assert value.index.is_unique                                   # so each lookup gives one number
    seeds = pd.read_csv(world.root / "reports/v2/weaker_likes_seeds.csv")
    assert seeds["seed"].tolist() == [*map(str, SEEDS), "average", "std"]
    for v in (LIKES, UNV, BOTH):
        recalls, found = [], []
        for s in SEEDS:
            with np.load(world.step / f"lists_{v}_seed{s}.npz") as z:
                assert z["user_ids"].tolist() == prep["user_ids"] and z["mixed"].shape[1] == 100
                hits = [len(t & set(r)) for t, r in zip(prep["targets"], z["mixed"])]
            found.append(sum(hits))
            recalls.append(np.mean([h / min(len(t), 100) for h, t in zip(hits, prep["targets"])]))
        assert value[("count", "mixed", v, "all", "correct_in_top4")] == pytest.approx(np.mean(found))
        assert value[("result", "mixed", v, "all", "Recall@100")] == pytest.approx(np.mean(recalls))
        column = seeds[f"overall_{v}"].astype(float)
        assert np.allclose(column, [*recalls, np.mean(recalls), np.std(recalls, ddof=1)])
        assert f"cold_{v}" in seeds
    assert sum(found) > 0

    choice = json.loads((world.root / STEP / "weaker_likes_choice.json").read_text())
    assert choice == out["choice"] and choice["git_commit"] and choice["pick"] in {LIKES, UNV, BOTH}
    assert choice["decision"] == (wl.STOP if choice["pick"] == LIKES else wl.GO)
    assert choice["settings"]["step4b"] == {"weights": WEIGHTS, "two_tower_seeds": SEEDS}
    assert [r["rows"] for r in choice["rows"]][1:] == [n_unv, n_three]
    summary = text[text.index("=== Summary in plain words"):]
    assert "earlier steps used the same people" in summary and "does NOT mean" in summary
    assert "go on to step 4c" in summary
    assert text.count("Loss per epoch") == text.count("minutes.") == 9
    assert "test window" not in text and "T2" not in text


def test_the_saved_lists(world):
    """likes_only is TwoTower with another seed, and the mix is 3 + 1 products."""
    out, data = world(), load_data(world)
    prep, common = out["prep"], data["common"]
    knn = ContentKNN().fit(data["inter"], data["items"], window="T1", content=np.load(
        "artifacts/v2/step3a/text_embeddings.npy"), **common)
    text = knn.recommend(prep["user_ids"], max(SIZES), prep["seen"])
    for (v, s), saved in out["lists"].items():
        tower, mixed = saved["two_tower"], saved["mixed"]
        if v == LIKES:
            model = TwoTower().fit(data["inter"], data["items"], window="T1", verbose=False,
                                   params=wl.tv.two_tower_params(world.cfg), **dict(common, seed=s))
            assert np.array_equal(tower, model.recommend(prep["user_ids"], 100, prep["seen"]))
            assert saved["loss"] == [h["loss"] for h in model.history] and len(saved["loss"]) == 2
        for row, t, x in zip(mixed, tower, text):
            pick = next(i for i in x if i not in set(t[:3]))
            assert row[:4].tolist() == [*t[:3], pick] and (row[4:] == -1).all()
    a, b, c = (out["lists"][(v, SEEDS[0])]["two_tower"] for v in (LIKES, UNV, BOTH))
    assert not np.array_equal(a, b) and not np.array_equal(b, c)


def test_later_events_change_no_list(world):
    data = load_data(world)
    inter = pd.read_parquet("interim/interactions.parquet")
    C = toy.CUT["T1"]
    users = sorted(inter.loc[(inter["ts"] < C) & (inter["label"] == 1), "user_id"].unique())
    late = inter["ts"] >= C
    changed = inter.copy()
    changed.loc[late, "label"] = 1 - changed.loc[late, "label"]
    changed.loc[late, "rating"] = 3.0
    changed = pd.concat([changed, pd.DataFrame({"user_id": users, "item_id": "i02", "ts": C, "label": 0,
                                                "rating": 3.0, "verified": True})], ignore_index=True)
    results = []
    for ev in (inter, changed):
        d = dict(data, inter=ev)
        weak = weaker_likes(ev, data["items"], C, WEIGHTS)
        prep = {"user_ids": users, "seen": wl.tw.rp.split.seen_items(ev, C)}
        results.append((weak, *wl.train_one(d, weak, world.cfg, 201, prep, 100)))
    (w1, r1, l1), (w2, r2, l2) = results
    pd.testing.assert_frame_equal(w1, w2)
    assert late.any() and len(w1) and np.array_equal(r1, r2) and l1 == l2


def test_check_group_never_influences_any_output(world, capsys):
    """Give the check users other correct products in the input file: nothing shown may change. All
    models are trained again."""
    first = world(published=None)
    text, saved = capsys.readouterr().out, files(world.root / "reports", world.root / "artifacts")

    path = world.root / "interim" / "interactions.parquet"
    inter = pd.read_parquet(path)
    window = (inter["ts"] >= toy.CUT["T1"]) & (inter["ts"] < toy.CUT["T2"]) & (inter["label"] == 1)
    prior = inter.loc[(inter["ts"] < toy.CUT["T1"]) & (inter["label"] == 1), "user_id"]
    users = sorted(set(inter.loc[window, "user_id"]) & set(prior))
    choose, check = choose_and_check_groups(users, 0.5, world.base["seed"])
    assert [u for u, c in zip(users, choose) if c] == first["prep"]["user_ids"]
    rows = inter.index[window & inter["user_id"].isin([u for u, c in zip(users, check) if c])]
    for j in rows:
        mine = set(inter.loc[inter["user_id"] == inter.loc[j, "user_id"], "item_id"])
        inter.loc[j, "item_id"] = next(f"i{n:02d}" for n in range(20) if f"i{n:02d}" not in mine)
    assert len(rows) > 0
    inter.to_parquet(path)

    shutil.rmtree(world.step)
    world(published=None)
    assert len(world.trained) == 9
    assert without_minutes(capsys.readouterr().out) == without_minutes(text)
    assert files(world.root / "reports", world.root / "artifacts") == saved


# ---------------------------------------------------------------------- stop and start again
def test_a_stopped_run_goes_on_with_the_missing_models(world, monkeypatch, capsys):
    full = world()
    want = files(world.root)
    shutil.rmtree(world.step)
    for name in ("weaker_likes.csv", "weaker_likes_seeds.csv"):
        (world.root / "reports/v2" / name).unlink()
    spy = wl.train_one

    def stops_at_the_fifth(*a):
        if len(world.trained) == 4:
            raise KeyboardInterrupt
        return spy(*a)
    monkeypatch.setattr(wl, "train_one", stops_at_the_fifth)
    with pytest.raises(KeyboardInterrupt):
        world()
    assert sorted(p.name for p in world.step.iterdir()) == sorted(
        f"lists_{v}_seed{s}.npz" for v, s in MODELS[:4])
    monkeypatch.setattr(wl, "train_one", spy)
    times = {p: p.stat().st_mtime_ns for p in world.step.iterdir()}
    again = world()
    assert len(world.trained) == 5 and {p: p.stat().st_mtime_ns for p in times} == times
    assert again["choice"] == full["choice"]
    pd.testing.assert_frame_equal(again["table"], full["table"])
    now = files(world.root)
    assert all(now[world.root / p] == want[world.root / p] for p in LISTS | RESULTS)

    capsys.readouterr()
    world()                                                        # everything is finished
    assert world.trained == [] and files(world.root) == now
    text = capsys.readouterr().out
    assert text.count("Already finished") == text.count("Loss per epoch") == 9


@pytest.mark.parametrize("what", ["empty", "cut off", "changed byte", "no info", "too narrow"])
def test_a_damaged_file_is_trained_again(world, capsys, what):
    world()
    want = files(world.root)
    path = world.step / f"lists_{UNV}_seed202.npz"
    data = path.read_bytes()
    if what == "empty":
        path.write_bytes(b"")
    elif what == "cut off":
        path.write_bytes(data[:len(data) // 2])
    elif what == "changed byte":
        half = len(data) // 2
        path.write_bytes(data[:half] + bytes([data[half] ^ 255]) + data[half + 1:])
    else:
        with np.load(path) as z:
            parts = {k: z[k] for k in z.files}
        if what == "no info":
            del parts["info"]
        else:
            parts["mixed"] = parts["mixed"][:, :50]
        np.savez_compressed(path, **parts)
    capsys.readouterr()
    world()
    assert "is damaged" in capsys.readouterr().out
    assert [s for s, _ in world.trained] == [202] and files(world.root) == want


def stops(world, message, error=SystemExit, **kw):
    before = files(world.root)
    with pytest.raises(error, match=message):
        world(**kw)
    assert world.trained == [] and files(world.root) == before


def change_settings(world, step, **new):
    path = world.root / "v2.yaml"
    v2 = yaml.safe_load(path.read_text())
    v2["v2"][step] |= new
    path.write_text(yaml.safe_dump(v2))


def test_other_settings_stop_the_run(world):
    world()
    change_settings(world, "step4b", weights={"unverified": 0.4, "three_star": 0.25})
    stops(world, "weights: saved .*0.5.*now .*0.4")
    change_settings(world, "step4b", weights=WEIGHTS)
    change_settings(world, "step3b", text_share=0.5)
    stops(world, "text_share: saved 0.25, now 0.5")
    change_settings(world, "step3b", text_share=0.25)
    path = world.root / "final.yaml"
    final = yaml.safe_load(path.read_text())
    final["models"]["two_tower"]["lr"] = 0.02
    path.write_text(yaml.safe_dump(final))
    stops(world, "two_tower: saved", published=None)


def test_other_people_stop_the_run(world):
    world()
    path = world.step / f"lists_{BOTH}_seed203.npz"
    with np.load(path) as z:
        parts = {k: z[k] for k in z.files}
    np.savez_compressed(path, **{**parts, "user_ids": parts["user_ids"][::-1]})
    stops(world, "the people are not the same")


def test_a_bad_write_is_never_renamed(world, tmp_path, monkeypatch):
    path = tmp_path / "x.npz"
    recs = np.arange(6).reshape(2, 3)
    settings = {"list_lengths": {"saved": 3}}
    out = wl.save_lists(path, ["a", "b"], recs, recs + 1, settings, [1.5, 0.1])
    assert np.array_equal(out["mixed"], recs + 1) and out["loss"] == [1.5, 0.1]
    old, real = path.read_bytes(), wl.read_file
    monkeypatch.setattr(wl, "read_file", lambda p: {**real(p), "mixed": recs})
    with pytest.raises(SystemExit, match="was not renamed"):
        wl.save_lists(path, ["a", "b"], recs + 2, recs + 3, settings, [1.0])
    assert path.read_bytes() == old


# ---------------------------------------------------------------------- other stops
def test_wrong_counts_stop_before_training(world, capsys):
    data = load_data(world)
    weak = weaker_likes(data["inter"], data["items"], toy.CUT["T1"], WEIGHTS)
    right, _ = wl.count_rows(data["inter"], data["items"], weak, toy.CUT["T1"])
    for kind in right:
        stops(world, "not the one of step 4a", expect_counts={**right, kind: right[kind] + 1})
    capsys.readouterr()
    world(expect_counts=right)
    assert "exactly the same" in capsys.readouterr().out


def test_count_rows():
    inter = pd.DataFrame([("ann", "a", 1, 1), ("ann", "b", 2, 1), ("bob", "a", 3, 1),
                          ("bob", "no_meta", 4, 1), ("bob", "b", 100, 1)],
                         columns=["user_id", "item_id", "ts", "label"])
    items = pd.DataFrame({"item_id": ["a", "b", "c", "no_meta"], "has_meta": [True] * 3 + [False]})
    weak = pd.DataFrame({"user_id": ["ann", "bob", "bob"], "item_id": ["c", "c", "b"],
                         "kind": ["unverified", "unverified", "three_star"]})
    counts, table = wl.count_rows(inter, items, weak, 100)
    assert counts == {"likes": 3, "unverified": 2, "three_star": 1}
    assert table.drop(columns="kind").to_numpy().tolist() == [[3, 2, 2, 0], [2, 2, 1, 1], [1, 1, 1, 0]]


def test_stops_before_loading_without_the_vectors(world, capsys):
    for name in ("npy", "json"):
        (world.root / "artifacts/v2/step3a" / f"text_embeddings.{name}").unlink()
    stops(world, "no saved text vectors.*Run step 3a first")
    assert "=== A." not in capsys.readouterr().out


def real_cfg():
    return load_v2_config(wl.tw.load_final())


def test_the_real_settings():
    cfg = real_cfg()
    assert cfg["v2"]["step4b"] == {"weights": WEIGHTS, "two_tower_seeds": SEEDS}   # fixed in advance
    assert wl.EXPECTED_COUNTS == {"likes": 910_732, "unverified": 30_242, "three_star": 45_143}
    wl.check_settings(cfg)
    assert wl.tv.two_tower_params(cfg)["epochs"] == 2
    assert {k: v for k, v in cfg.items() if k != "v2"} == wl.tw.load_final()


@pytest.mark.parametrize("step, wrong, message", [
    ("step4b", {"weights": {"unverified": 0.5}}, "weights"),
    ("step4b", {"weights": {"unverified": 0, "three_star": 0.25}}, "weights"),
    ("step4b", {"weights": {"unverified": 0.5, "three_star": 1.5}}, "weights"),
    ("step4b", {"two_tower_seeds": [201]}, "seeds"),
    ("step4b", {"two_tower_seeds": [201, 201]}, "seeds"),
    ("step4b", {"two_tower_seeds": [42, 201]}, "seeds"),
    ("step3b", {"text_share": 0}, "text_share")])
def test_wrong_settings(step, wrong, message):
    cfg = real_cfg()
    cfg["v2"][step] |= wrong
    with pytest.raises(ValueError, match=message):
        wl.check_settings(cfg)


# ---------------------------------------------------------------------- average over seeds
def toy_results(targets=None):
    cfg = {"seed": 1, "eval": {"k_retrieval": 4, "k_rank": 2, "bootstrap_samples": 200,
                               "ci_level": 0.95}}
    slices = {0: "warm", 1: "warm", 2: "cold", 3: "cold", 4: "warm", 5: "longtail"}
    targets = targets or [{0, 2}, {1}, {4, 0}]
    recs = [np.array([[0, 1, 4, 5], [0, 4, 5, 2], [1, 0, 2, 3]]),
            np.array([[0, 2, 4, 5], [1, 4, 5, 2], [1, 5, 2, 3]])]
    return [evaluate(r, targets, slices, cfg, user_ids=["a", "b", "c"]) for r in recs]


def test_average_equals_a_hand_calculation():
    each = toy_results()
    avg = wl.average_results(each)
    assert avg.per_user[("all", "Recall@4")].tolist() == [0.75, 0.5, 0.25]     # (.5+1)/2, (0+1)/2 ...
    cold = avg.per_user[("cold", "Recall@4")]
    assert cold[0] == 0.5 and np.isnan(cold[1:]).all()             # no cold target: stays NaN
    assert np.isnan(avg.per_user[("longtail", "Recall@4")]).all()
    t = avg.table.set_index(["slice", "metric"])
    assert t.loc[("all", "Recall@4"), "mean"] == pytest.approx(0.5)
    assert t.loc[("cold", "Recall@4"), "n_users"] == 1 and t["unstable"].all()
    assert list(avg.table.columns) == list(each[0].table.columns)
    lo, hi = t.loc[("all", "Recall@4"), ["ci_lo", "ci_hi"]]
    assert 0.25 <= lo < 0.5 < hi <= 0.75                           # people are resampled, not seeds
    pd.testing.assert_frame_equal(wl.average_results([each[0]] * 3).table.drop(columns="unstable"),
                                  each[0].table.drop(columns="unstable"))
    with pytest.raises(ValueError, match="same people"):
        wl.average_results([each[0], toy_results([{0}, {1}, {4}])[1]])


@pytest.mark.parametrize("ours, version_1, warns", [
    (0.080, 0.080, False), (0.080, 0.0829, False), (0.080, 0.0835, True), (0.0835, 0.080, True),
    (np.nan, 0.080, True)])
def test_version_1_warning(ours, version_1, warns):
    assert (wl.version_1_warning(ours, version_1, 100) is not None) == warns


# ---------------------------------------------------------------------- decision rule
U_L, B_L, B_U = wl.PAIRS


def diffs(overall, cold=None):
    """(run, against) -> CI of the difference; the CIs are SAME unless given."""
    rows = []
    for a, b in wl.PAIRS:
        for g, given in (("all", overall), ("cold", cold), ("warm", None)):
            lo, hi = (given or {}).get((a, b), SAME)
            rows.append((a, b, g, "Recall@100", (lo + hi) / 2, lo, hi))
            rows.append((a, b, g, "NDCG@10", 0.5, 0.4, 0.6))       # must be ignored
    return pd.DataFrame(rows, columns=["run", "against", "item_group", "metric", "value", "ci_lo",
                                       "ci_hi"])


@pytest.mark.parametrize("overall, cold, pick", [
    ({}, {}, LIKES), ({U_L: DOWN, B_L: DOWN}, {}, LIKES),          # none passes
    ({B_U: UP}, {}, LIKES),                                        # not enough without a pass
    ({}, {U_L: UP, B_L: UP}, LIKES),                               # a cold gain alone is not enough
    ({U_L: UP}, {}, UNV), ({U_L: UP, B_U: UP}, {}, UNV),           # only one passes
    ({B_L: UP}, {}, BOTH), ({B_L: UP, B_U: DOWN}, {}, BOTH),
    ({U_L: UP, B_L: UP, B_U: UP}, {}, BOTH),                       # both, with a clear difference
    ({U_L: UP, B_L: UP}, {}, UNV),                                 # both, without one
    ({U_L: UP, B_L: UP, B_U: DOWN}, {}, UNV),
    ({U_L: UP, B_L: UP, B_U: (0.0, 0.002)}, {}, UNV),              # 0 is not above 0
    ({U_L: (0.0, 0.002)}, {}, LIKES),
    ({U_L: UP}, {U_L: DOWN}, LIKES), ({B_L: UP}, {B_L: DOWN}, LIKES),          # a clear cold drop
    ({U_L: UP, B_L: UP, B_U: UP}, {B_L: DOWN}, UNV),
    ({U_L: UP, B_L: UP}, {U_L: DOWN}, BOTH),
    ({U_L: UP}, {U_L: (-0.002, 0.0)}, UNV),                        # 0 in the CI: no clear drop
    ({U_L: UP, B_L: UP, B_U: UP}, {B_U: DOWN}, BOTH),              # the rule: overall only here
    ({U_L: NAN}, {}, LIKES), ({U_L: UP}, {U_L: NAN}, LIKES),       # a missing number never passes
    ({U_L: (0.001, np.nan)}, {}, LIKES), ({B_L: UP}, {B_L: (np.nan, 0.002)}, LIKES),
    ({U_L: UP, B_L: UP, B_U: NAN}, {}, UNV), ({U_L: UP, B_L: UP, B_U: (0.001, np.nan)}, {}, UNV),
])
def test_decision_rule(overall, cold, pick):
    got, why = wl.pick_variant(diffs(overall, cold), 100)
    assert got == pick and len(why) == 3
    assert why[0].startswith(f"{UNV}: ") and why[1].startswith(f"{BOTH}: ")
    if pick == LIKES:
        assert "PASS" not in why[0] + why[1] and "avg_mix_100 stays" in why[2]
    else:
        assert "PASS" in why[0 if pick == UNV else 1]


@pytest.mark.parametrize("pair, group, pick", [
    (U_L, "all", BOTH), (U_L, "cold", BOTH), (B_L, "all", UNV), (B_L, "cold", UNV), (B_U, "all", UNV)])
def test_an_absent_row_never_passes(pair, group, pick):
    d = diffs({U_L: UP, B_L: UP, B_U: UP})
    assert wl.pick_variant(d, 100)[0] == BOTH
    gone = (d["run"] == pair[0]) & (d["against"] == pair[1]) & (d["item_group"] == group)
    assert wl.pick_variant(d[~gone], 100)[0] == pick


def test_no_test_window_option():
    opts = {o for a in wl.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--interim", "--artifacts", "--reports"}
    assert (wl.WINDOW, wl.CUT) == ("validation", "T1")
