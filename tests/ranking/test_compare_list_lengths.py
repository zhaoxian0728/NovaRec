"""scripts/ranking/compare_list_lengths.py on toy data (no real files, CPU, tiny network).

The toy "version 1" files are made by the real version 1 scripts, so its checks can stay on.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.ranking import compare_list_lengths as cl

from novarec.config import ROOT
from novarec.eval.user_groups import choose_and_check_groups
from novarec.ranking.features import build_ranker_table
from tests.ranking import test_run_ranker as ranker_toy
from tests.retrieval import test_train_windows as toy
from tests.retrieval.test_check_candidate_mix import files

SIZES = [4, 6, 8]
OFF = {"published": None, "tuning_csv": None}
V1, BASE = cl.VERSION_1, "new_4"


@pytest.fixture(scope="module")
def version_1(tmp_path_factory):
    """Toy version 1, made once: train_windows.py, then run_ranker.py, with lists of 4."""
    root = tmp_path_factory.mktemp("version_1")
    cfg, interim, art, final_path = toy.setup(root)
    items = pd.read_parquet(interim / "items.parquet")
    items["categories"] = [["Sports & Outdoors", f"C{j % 3}", f"L{j % 5}"]
                           for j in range(len(items))]
    items.to_parquet(interim / "items.parquet")
    cfg["ranker"] = dict(cfg["ranker"], n_candidates=SIZES[0])
    pub = root / "published"
    rep = toy.tw.run(str(interim), str(art), cfg, final_path=final_path, tuning_csv=None,
                     out_csv=str(pub / "candidate_report.csv"))["report"]
    toy.tuning_csv_from(rep, pub / "val_tuning.csv")
    cl.rr.run(str(interim), str(art), cfg, final_path=final_path, tuning_csv=None, expect_t0=None,
              reports=str(pub))
    return root, cfg


@pytest.fixture
def world(version_1, tmp_path, monkeypatch):
    source, cfg = version_1
    root = tmp_path / "w"
    shutil.copytree(source, root)
    art, pub = root / "artifacts", root / "published"

    def settings(**step1b):
        (root / "v2.yaml").write_text(yaml.safe_dump({"v2": {
            "artifacts_subdir": "v2", "reports_dir": "reports/v2", "choose_frac": 0.5,
            "step1b": {"list_sizes": SIZES, "users_per_chunk": 6, "t0_recall_tol": 0.003,
                       **step1b}}}))
    settings()
    monkeypatch.chdir(root)

    def go(**kw):
        return cl.run("interim", "artifacts", cfg=cfg, **{
            "final_path": root / "final.yaml", "v2_path": root / "v2.yaml", "published": pub,
            "tuning_csv": pub / "val_tuning.csv", "expect_users": None, "expect_hits": None, **kw})
    go.root, go.art, go.pub, go.settings, go.cfg = root, art, pub, settings, cfg
    go.results = [root / "reports" / "v2" / "list_length.csv",
                  art / "v2" / "step1b" / "list_length_choice.json"]
    return go


# ---------------------------------------------------------------------- end to end
def test_writes_only_the_v2_files(world, capsys):
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world()
    text = capsys.readouterr().out
    after = files(world.root)
    assert {p: after[p] for p in before} == before                 # version 1 files unchanged
    assert files(*repo) == repo_before
    new = {p.relative_to(world.root).as_posix() for p in set(after) - set(before)}
    n_parts = -(-len(out["prep"]["user_ids"]) // 6)
    step = "artifacts/v2/step1b"
    assert n_parts > 1 and new == {
        "reports/v2/list_length.csv", f"{step}/list_length_choice.json",
        "artifacts/v2/models/two_tower_T0.pt", "artifacts/v2/models/two_tower_T0_last.pt",
        f"{step}/candidates_T0.parquet",
        *(f"{step}/candidates_T1/part_{j:03d}.parquet" for j in range(n_parts)),
        *(f"{step}/{name}" for n in SIZES for name in (f"ranker_{n}.json", f"top100_{n}.npz"))}

    csv, choice = pd.read_csv(world.results[0]), json.loads(world.results[1].read_text())
    assert not csv.duplicated(["kind", "run", "against", "item_group", "metric"]).any()
    assert set(csv["run"]) == {V1, "new_4", "new_6", "new_8"}
    assert set(csv["user_group"]) == {"choose"} and csv["unstable"].all()       # toy: few users
    pairs = csv.loc[csv["kind"] == "difference", ["run", "against"]].drop_duplicates()
    assert set(map(tuple, pairs.to_numpy())) == {
        ("new_4", V1), ("new_6", V1), ("new_8", V1), ("new_6", BASE), ("new_8", BASE),
        ("new_8", "new_6")}
    assert {"diversity", "cold_share", "coverage"} <= set(csv.loc[csv["kind"] == "top10", "metric"])
    assert choice == out["choice"] and choice["list_size"] in SIZES and choice["git_commit"]
    assert set(choice["training"]) == {"4", "6", "8"}
    assert text.count("PASS\n") == 3                    # version 1 ranker, T0 model, T1 model
    assert "test window" not in text and "T2" not in text

    for n in SIZES:                                                # the baseline for step 2
        with np.load(world.art / "v2" / "step1b" / f"top100_{n}.npz") as z:
            assert z["user_ids"].tolist() == out["prep"]["user_ids"]
            assert z["recs"].shape[1] == 100
            assert np.array_equal(z["recs"], out["recs"][f"new_{n}"][:, :100])
            assert ((z["recs"] >= 0).sum(axis=1) <= n).all()


def test_shortest_list_reproduces_version_1(world):
    """Same length, settings and data as version 1: the new code must give the same lists."""
    out = world()
    assert np.array_equal(out["recs"][BASE], out["recs"][V1])
    assert out["choice"]["warning"] is None


def test_new_block_size_leaves_no_old_parts(world):
    world.settings(users_per_chunk=3)
    first = world()
    folder = world.art / "v2" / "step1b" / "candidates_T1"
    many = len(list(folder.iterdir()))
    (folder / "notes.txt").write_text("not a part file")
    world.settings(users_per_chunk=100)
    second = world(resume=True)
    assert many > 1
    assert sorted(p.name for p in folder.iterdir()) == ["notes.txt", "part_000.parquet"]
    assert all(np.array_equal(first["recs"][r], second["recs"][r]) for r in first["recs"])


def test_check_group_never_influences_any_output(world, capsys):
    """Give the check users other correct products in the input file: nothing shown may change."""
    world(**OFF)                                                   # trains the T0 model
    capsys.readouterr()
    first = world(**OFF)
    text, saved = capsys.readouterr().out, files(world.root / "reports", world.art)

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

    world(**OFF)
    assert capsys.readouterr().out == text
    assert files(world.root / "reports", world.art) == saved


def test_late_hits_match_a_hand_count(world):
    out = world()
    t = out["table"][out["table"]["kind"] == "count"]              # other kinds repeat the keys
    t = t.set_index(["kind", "run", "item_group", "metric"])["value"]
    for run, recs in out["recs"].items():
        total = late = 0
        for row, tt, target in zip(recs, out["tt"], out["prep"]["targets"]):
            for i in row[:10]:
                total += i in target
                late += i in target and i not in tt[:4]
        assert t[("count", run, "all", "correct_in_top10")] == total > 0
        assert t[("count", run, "all", "correct_in_top10_from_5_on")] == late
    assert late > 0                                                # the longest list has some
    assert t[("count", BASE, "all", "correct_in_top10_from_5_on")] == 0


# ---------------------------------------------------------------------- stops
def damage(world, what):
    ranked = world.art / "ranked_T1.parquet"
    if what == "missing":
        ranked.unlink()
    elif what == "damaged":
        ranked.write_bytes(b"half a file")
    elif what == "empty":
        ranked.write_bytes(b"")
    elif what == "other order":
        r = pd.read_parquet(ranked)
        r["ranker_rank"] = r.groupby("user_id")["ranker_rank"].transform("max") + 1 - r[
            "ranker_rank"]
        r["ranker_rank"] += 10                                     # nothing in the top 10
        r.to_parquet(ranked)
    else:
        p = world.pub / "candidate_report.csv"
        r = pd.read_csv(p)
        r.loc[(r["window"] == "T0") & (r["measure"] == "Recall@100"), "value"] += 0.0031
        r.to_csv(p, index=False)


@pytest.mark.parametrize("what, message", [
    ("missing", "missing or unreadable"), ("damaged", "missing or unreadable"),
    ("empty", "missing or unreadable"), ("other order", "does not match the published"),
    ("T0 model", "T0 Two-Tower")])
def test_stops_before_any_result(world, capsys, what, message):
    damage(world, what)
    before = files(world.root)
    with pytest.raises(SystemExit, match=message):
        world()
    new = {p.name for p in set(files(world.root)) - set(before)}
    text = capsys.readouterr().out
    assert "=== E." not in text and "Training users" not in text
    if what == "T0 model":
        assert new == {"two_tower_T0.pt", "two_tower_T0_last.pt"}  # the model, but no result
        assert "expected" in text and "difference -0.003100" in text and "TOO FAR" in text
    else:
        assert not new


def test_t0_model_inside_the_tolerance_passes(world):
    p = world.pub / "candidate_report.csv"
    r = pd.read_csv(p)
    r.loc[(r["window"] == "T0") & (r["measure"] == "Recall@100"), "value"] += 0.0029
    r.to_csv(p, index=False)
    world()
    assert all(p.exists() for p in world.results)


def test_shortest_size_must_be_version_1s(world):
    world.settings(list_sizes=[6, 8])
    with pytest.raises(ValueError, match="version 1"):
        world()


# ---------------------------------------------------------------------- tables
@pytest.fixture
def ranker_data(tmp_path):
    """Toy data of the version 1 ranker tests, in the form this script uses."""
    cfg, _, art, _ = ranker_toy.setup(tmp_path)
    inter, items = ranker_toy.toy_events()
    index = json.loads((art / "features" / "item_index.json").read_text())
    content = {w: np.load(art / "features" / w / "content.npy") for w in ("T0", "T1")}
    data = {"inter": inter, "items": items, "content": content,
            "common": {"cutoffs": ranker_toy.CUT, "item_index": index}}
    return data, art, cfg


def expected_table(data, path, n, window, labels=None):
    """The features built directly, with the text vectors and the cutoff of `window`."""
    c = pd.read_parquet(path)
    return build_ranker_table(c[c["rank"] <= n], data["inter"], data["items"],
                              as_of=ranker_toy.CUT[window], labels=labels,
                              content=data["content"][window],
                              item_index=data["common"]["item_index"])


def spy(monkeypatch, name):
    tables, real = [], getattr(cl.rr, name)
    monkeypatch.setattr(cl.rr, name, lambda *a, **kw: tables.append(real(*a, **kw)) or tables[-1])
    return tables


@pytest.mark.parametrize("n", [5, 12])
def test_blocks_give_the_same_features_and_order(ranker_data, tmp_path, monkeypatch, n):
    data, art, cfg = ranker_data
    model, _ = cl.train_for_size(data, art / "candidates_T0.parquet", n, cfg)
    monkeypatch.setattr(cl.rr, "check_features", lambda *a: None)  # tiny blocks: maybe none cold
    tables = spy(monkeypatch, "validation_table")
    path = art / "candidates_T1.parquet"
    cands = pd.read_parquet(path)
    users = list(cands["user_id"].unique())
    at_once = cl.score_in_blocks(model, data, [(path, users)], n, 100)
    parts = []
    for s in range(0, len(users), 7):
        p = tmp_path / f"part_{s}.parquet"
        cands[cands["user_id"].isin(users[s:s + 7])].to_parquet(p, index=False)
        parts.append((p, users[s:s + 7]))
    blocks = cl.score_in_blocks(model, data, parts, n, 100)
    assert len(parts) > 2 and np.array_equal(at_once, blocks)
    whole, *pieces = tables
    assert whole["rank"].max() == n
    pd.testing.assert_frame_equal(whole, pd.concat(pieces, ignore_index=True), check_exact=True)
    pd.testing.assert_frame_equal(whole, expected_table(data, path, n, "T1"), check_exact=True)


def test_training_labels_come_from_before_t1(ranker_data, monkeypatch):
    data, art, cfg = ranker_data
    tables = spy(monkeypatch, "training_table")
    path = art / "candidates_T0.parquet"
    cl.train_for_size(data, path, 8, cfg)
    ev = data["inter"]
    ok = ev[(ev["ts"] >= 100) & (ev["ts"] < 200) & (ev["label"] == 1)]
    allowed = set(zip(ok["user_id"], ok["item_id"]))
    pos = tables[0][tables[0]["y"] == 1]
    assert len(pos) > 0 and set(zip(pos["user_id"], pos["item_id"])) <= allowed
    assert tables[0]["rank"].max() == 8
    full = expected_table(data, path, 8, "T0", ok[["user_id", "item_id"]])
    full = full[full["user_id"].isin(set(tables[0]["user_id"]))].reset_index(drop=True)
    pd.testing.assert_frame_equal(tables[0], full, check_exact=True)

    changed, late = ev.copy(), ev["ts"] >= 200
    changed.loc[late, "label"] = 1 - changed.loc[late, "label"]
    changed.loc[late, "item_id"] = "i05"
    cl.train_for_size(dict(data, inter=changed), path, 8, cfg)
    pd.testing.assert_frame_equal(tables[0], tables[1], check_exact=True)


# ---------------------------------------------------------------------- decision rule
UP, SAME, DOWN = (0.001, 0.003), (-0.001, 0.001), (-0.003, -0.001)     # 95% CIs
NAN = (np.nan, np.nan)


def diffs(overall, cold=None):
    """(run, against) -> CI of the overall difference; the cold CI is SAME unless given."""
    rows = []
    for a, b in cl.pairs_to_compare([100, 200, 500]):
        for g, (lo, hi) in (("all", overall.get((a, b), SAME)),
                            ("cold", (cold or {}).get((a, b), SAME))):
            rows.append((a, b, g, "NDCG@10", (lo + hi) / 2, lo, hi))
            rows.append((a, b, g, "Recall@100", 0.5, 0.4, 0.6))        # must be ignored
    return pd.DataFrame(rows, columns=["run", "against", "item_group", "metric", "value", "ci_lo",
                                       "ci_hi"])


V200, V500 = ("new_200", V1), ("new_500", V1)
B200, B500 = ("new_200", "new_100"), ("new_500", "new_100")
BOTH = {V200: UP, B200: UP, V500: UP, B500: UP}
LONGEST = ("new_500", "new_200")


@pytest.mark.parametrize("overall, cold, pick", [
    ({}, {}, 100),                                                 # none passes
    ({V200: UP, B200: UP}, {}, 200),                               # only 200
    ({V500: UP, B500: UP}, {}, 500),                               # only 500
    ({V500: UP, B500: UP, LONGEST: DOWN}, {}, 500),                # 200 did not pass: not compared
    ({**BOTH, LONGEST: UP}, {}, 500),                              # both, 500 clearly better
    (BOTH, {}, 200),                                               # both, no clear winner
    ({V200: UP, V500: UP}, {}, 100),                               # better than version 1 only
    ({B200: UP, B500: UP}, {}, 100),                               # better than new 100 only
    ({**BOTH, LONGEST: UP}, {V500: DOWN}, 200),                    # clear cold drop
    (BOTH, {B200: DOWN}, 500),
    (BOTH, {V200: DOWN, B500: DOWN}, 100),
    (BOTH, {V200: UP, V500: (-0.002, 0.0)}, 200),                  # 0 in the CI: no clear drop
    ({**BOTH, V200: (0.0, 0.002), V500: (0.0, 0.002)}, {}, 100),   # 0 is not above 0
    (BOTH, {V200: NAN, V500: NAN}, 100),                           # no cold users: cannot pass
])
def test_decision_rule(overall, cold, pick):
    got, why = cl.pick_list_size(diffs(overall, cold), [100, 200, 500], 10)
    assert got == pick
    assert why[0].startswith("List of 200:") and any(w.startswith("List of 500:") for w in why)
    assert ("stays at 100" in why[-1]) == (pick == 100)


@pytest.mark.parametrize("ci, warns", [(SAME, False), ((0.0, 0.0), False), ((0.0, 0.002), False),
                                       (UP, True), (DOWN, True)])
def test_warning_if_the_new_100_differs_from_version_1(ci, warns):
    text = cl.retraining_warning(diffs({("new_100", V1): ci}), 100, 10)
    assert (text is not None) == warns
    assert not warns or "WARNING" in text


def test_no_test_window_option():
    opts = {o for a in cl.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--interim", "--artifacts", "--reports", "--resume"}
    assert (cl.WINDOW, cl.CUT) == ("validation", "T1")
