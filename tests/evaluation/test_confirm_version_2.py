"""scripts/evaluation/confirm_version_2.py on toy data (no real files, CPU).

The toy files of steps 1b to 5a are made once by the real scripts, then copied for each test. Toy lists
hold only 4 products.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.evaluation import confirm_version_2 as cf
from scripts.ranking import choose_variety as cv
from xgboost import XGBRanker

from novarec.config import ROOT
from novarec.data import split
from novarec.eval.user_groups import choose_and_check_groups
from novarec.v2_config import load_v2_config
from tests.ranking.test_choose_variety import answers, saved_rankers, step_3b
from tests.ranking.test_compare_averaged_rankers import SEEDS, change_npz, nothing_found, step_2a
from tests.ranking.test_compare_list_lengths import version_1
from tests.ranking.test_compare_pair_methods import step_1b
from tests.ranking.test_compare_text_vectors import load_data, step_3a
from tests.retrieval import test_train_windows as toy
from tests.retrieval.test_check_candidate_mix import files

__all__ = ["step_1b", "step_2a", "step_3a", "step_3b", "version_1"]        # fixtures, used by name below
OLD, NEW, POP = cf.OLD, cf.NEW, cf.POPULAR
STEP = "artifacts/v2/step5c"
LISTS = {f"{STEP}/top100_{x}.npz" for x in (OLD, NEW, POP)}
PREPARED = LISTS | {f"{STEP}/{x}.json" for x in ("people", "relevance_people", "manifest")}
SCORED = {f"{STEP}/scoring_started.json", f"{STEP}/confirmation.csv", f"{STEP}/confirmation.json",
          "reports/v2/confirmation.csv"}
STEP_5C = {"mmr_lambda": 0.85, "score_tol": 0.0001, "relevance_people": 3}


@pytest.fixture(scope="module")
def step_5a(step_3b):
    """Everything steps 1b to 5a save, plus the settings of step 5c."""
    root, cfg = step_3b
    v2 = yaml.safe_load((root / "v2.yaml").read_text())
    v2["v2"]["step5c"] = STEP_5C
    (root / "v2.yaml").write_text(yaml.safe_dump(v2))
    shutil.copy(cf.DEFAULT_YAML, root / "default.yaml")
    out = cv.run(str(root / "interim"), str(root / "artifacts"), str(root / "reports" / "v2"), cfg=cfg,
                 final_path=root / "final.yaml", v2_path=root / "v2.yaml", published=root / "published",
                 expect_users=None)
    path = root / "artifacts" / "v2" / "step5a" / "variety_choice.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "lambda": 0.85}))     # toy data picks 1.0
    return root, cfg, out


def make_world(source, cfg, root):
    shutil.copytree(source, root)
    paths = {"final_path": root / "final.yaml", "v2_path": root / "v2.yaml",
             "default_path": root / "default.yaml"}

    class World:
        v2, base, step = root / "artifacts" / "v2", cfg, root / STEP
        old = v2 / "step3b"

        def prepare(self, **kw):
            return cf.prepare("interim", "artifacts", cfg=cfg, **{
                **paths, "published": root / "published", "expect_users": None, "expect_check": None,
                "commit": "toyA", **kw})

        def score(self, **kw):
            return cf.score("interim", "artifacts", cfg=cfg, **{**paths, "commit": "toyB", **kw})
    w = World()
    w.root = root
    w.cfg = load_v2_config(cf.tw.load_final(root / "final.yaml", cfg), root / "v2.yaml")
    return w


@pytest.fixture
def world(step_5a, tmp_path, monkeypatch):
    w = make_world(*step_5a[:2], tmp_path / "w")
    monkeypatch.chdir(w.root)
    return w


@pytest.fixture(scope="module")
def frozen(step_5a, tmp_path_factory):
    """A world after --prepare."""
    w = make_world(*step_5a[:2], tmp_path_factory.mktemp("frozen") / "w")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(w.root)
        w.prepare()
    return w


@pytest.fixture
def ready(frozen, tmp_path, monkeypatch):
    """A fresh copy of the world after --prepare."""
    w = make_world(frozen.root, frozen.base, tmp_path / "r")
    monkeypatch.chdir(w.root)
    return w


def new_files(root, before):
    return {p.relative_to(root).as_posix() for p in set(files(root)) - set(before)}


# ---------------------------------------------------------------------- end to end
def test_only_the_new_folders_change_and_nothing_is_trained(world, capsys, monkeypatch):
    monkeypatch.setattr(XGBRanker, "fit", None)
    monkeypatch.setattr("novarec.models.two_tower.TwoTower._train", None)
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    made = world.prepare()
    text = capsys.readouterr().out
    assert new_files(world.root, before) == PREPARED
    assert text.count("  PASS  ") == 10 and "FAIL" not in text and "NO SCORE of the check group" in text
    assert text.count("ok\n") == 9                                 # the order and 2 x 4 numbers

    out = world.score()
    text = capsys.readouterr().out
    assert new_files(world.root, before) == PREPARED | SCORED
    after = files(world.root)
    assert {p: after[p] for p in before} == before and files(*repo) == repo_before
    for words in ("not scored on the test window", "cold results may look too good",
                  "speed of version 2 was not measured", "NOT \"liked it\"", "UNSTABLE"):
        assert words in text
    assert "T2" not in text

    # the groups, and the lists that were scored
    users = json.loads((world.step / "people.json").read_text())
    assert out["prep"]["user_ids"] == users == made["people"]["user_ids"]
    for name, recs in made["lists"].items():
        assert np.array_equal(out["recs"][name], recs) and recs.shape == (len(users), 100)
        assert (recs[:, 0] >= 0).all()

    # the main numbers by hand
    t = pd.read_csv("reports/v2/confirmation.csv")
    assert (world.step / "confirmation.csv").read_bytes() == (
        world.root / "reports/v2/confirmation.csv").read_bytes()
    assert set(t["user_group"]) == {"check"} and set(t["correct_is"]) == {"liked", "any_review"}
    assert not t.duplicated(["correct_is", "kind", "run", "against", "item_group", "metric"]).any()
    ndcg = {}
    for look, targets in (("liked", out["prep"]["targets"]), ("any_review", out["second_targets"])):
        mine = t[(t["correct_is"] == look) & (t["item_group"] == "all")]
        value = mine[mine["kind"] == "result"].set_index(["run", "metric"])["value"]
        for name, recs in out["recs"].items():
            each = [sum((i in x) / np.log2(p + 2) for p, i in enumerate(r[:10]))
                    / sum(1 / np.log2(p + 2) for p in range(min(10, len(x))))
                    for r, x in zip(recs, targets)]
            assert value[(name, "NDCG@10")] == pytest.approx(np.mean(each))
            assert value[(name, "Recall@10")] == pytest.approx(
                np.mean([len(set(r[:10]) & x) / len(x) for r, x in zip(recs, targets)]))
            ndcg[(look, name)] = np.array(each)
        d = mine[(mine["kind"] == "difference") & (mine["metric"] == "NDCG@10")]
        assert list(d[["run", "against"]].itertuples(index=False, name=None)) == [(NEW, OLD)]
        assert d["value"].item() == pytest.approx((ndcg[(look, NEW)] - ndcg[(look, OLD)]).mean(), abs=1e-9)
    main, second = (t[t["correct_is"] == x] for x in ("liked", "any_review"))
    assert set(main.loc[main["kind"] == "difference", "metric"]) == {"Recall@100", "Recall@10", "NDCG@10",
                                                                     "diversity"}
    assert set(second["metric"]) == {"Recall@10", "NDCG@10"}
    assert {"diversity", "cold_share", "coverage"} <= set(main.loc[main["kind"] == "top10", "metric"])
    for g in ("all", "cold", "longtail", "warm"):
        assert {"result", "difference", "count"} <= set(main.loc[main["item_group"] == g, "kind"])

    done = json.loads((world.step / "confirmation.json").read_text())
    assert done == out["result"] and (done["prepare_commit"], done["score_commit"]) == ("toyA", "toyB")
    assert done["decision"] in ("CONFIRMED", "NOT CONFIRMED") and len(done["why"]) == 2
    assert done["settings"]["step5c"] == STEP_5C
    diffs = main[main["kind"] == "difference"]
    assert (done["decision"], done["why"]) == cf.decide(diffs, 10)


def test_the_two_groups_and_the_people_for_the_relevance_check(ready, step_5a):
    users = json.loads((ready.step / "people.json").read_text())
    choose = step_5a[2]["prep"]["user_ids"]
    data = load_data(ready)
    tg, _ = split.eval_targets(data["inter"], data["items"], 200, 200, 300, 5)
    everyone = sorted(tg["user_id"].unique())
    assert not set(users) & set(choose) and sorted([*users, *choose]) == everyone
    drawn = json.loads((ready.step / "relevance_people.json").read_text())
    assert drawn["user_group"] == "check" and len(set(drawn["user_ids"])) == 3
    assert set(drawn["user_ids"]) <= set(users)
    assert cf.draw_relevance_people(users, 3, 42) == drawn["user_ids"]


def test_200_people_are_drawn_the_same_way_every_time():
    users = [f"u{j:05d}" for j in range(21_792)]
    a = cf.draw_relevance_people(users, 200, 42)
    assert a == cf.draw_relevance_people(users, 200, 42) != cf.draw_relevance_people(users, 200, 43)
    assert len(set(a)) == 200 and set(a) <= set(users) and a == sorted(a)
    with pytest.raises(SystemExit, match="only 5 people"):
        cf.draw_relevance_people(users[:5], 6, 42)


def test_prepare_can_run_again_and_gives_the_same_files(ready):
    before = files(ready.step)
    ready.prepare()
    assert files(ready.step) == before


# ---------------------------------------------------------------------- the list function
def group_lists(world, people=None, inter=None):
    data = load_data(world)
    if inter is not None:
        data["inter"] = inter
    vectors = np.load(world.v2 / "step3a" / "text_embeddings.npy")
    art = world.root / "artifacts"
    models, _ = cf.load_models(data, world.cfg, art, vectors, saved_rankers(world))
    users = people or json.loads((world.step / "people.json").read_text())
    seen = split.seen_items(data["inter"], toy.CUT["T1"])
    return cf.make_lists({"user_ids": users, "seen": seen}, data, models, world.cfg, art)


def test_the_choose_group_gets_exactly_the_lists_of_step_5a(ready, step_5a):
    out = step_5a[2]
    made = group_lists(ready, out["prep"]["user_ids"])
    assert np.array_equal(made["final"][NEW], out["recs"]["v2_mmr_0.85"])
    assert np.array_equal(made["final"][OLD], out["recs"][OLD])
    assert np.array_equal(made["before_mmr"], out["recs"]["v2_mmr_1.0"])
    assert not np.array_equal(made["final"][NEW], made["before_mmr"])          # MMR did something


def test_events_from_t1_on_change_no_list(ready):
    inter = pd.read_parquet("interim/interactions.parquet")
    users = json.loads((ready.step / "people.json").read_text())
    late, changed = inter["ts"] >= toy.CUT["T1"], inter.copy()
    changed.loc[late, ["item_id", "label"]] = ["i01", 1]
    changed = pd.concat([changed, pd.DataFrame({"user_id": users, "item_id": "i02", "ts": toy.CUT["T1"],
                                                "label": 1})], ignore_index=True)
    a, b = group_lists(ready, inter=inter), group_lists(ready, inter=changed)
    other = {f"i{j:02d}": f"i{(j + 1) % 12:02d}" for j in range(12)}            # as many likes as before
    early = inter.assign(item_id=inter["item_id"].where(late, inter["item_id"].replace(other)))
    c = group_lists(ready, inter=early)                            # the test can fail
    assert late.any() and all(np.array_equal(a["final"][x], b["final"][x]) for x in (OLD, NEW))
    assert not np.array_equal(a["final"][NEW], c["final"][NEW])
    with np.load(ready.step / f"top100_{NEW}.npz") as z:
        assert np.array_equal(z["recs"], a["final"][NEW][:, :100])


def test_prepare_shows_and_saves_nothing_about_the_check_group(world, capsys):
    """Other correct products for the check people: the same text and files, but another data hash."""
    world.prepare(published=None)
    text, saved = capsys.readouterr().out, files(world.step)
    man = json.loads((world.step / "manifest.json").read_text())
    choose = answers(world, "check")
    assert not set(choose) & set(json.loads((world.step / "people.json").read_text()))
    world.prepare(published=None)
    assert capsys.readouterr().out == text
    new, path = files(world.step), world.step / "manifest.json"
    assert {p for p in saved if new[p] != saved[p]} == {path} and set(new) == set(saved)
    other = json.loads(path.read_text())
    assert other["must_match"].pop("interactions.parquet") != man["must_match"].pop("interactions.parquet")
    assert other == man


# ---------------------------------------------------------------------- --prepare stops
def prepare_stops(world, capsys, message, **kw):
    before = files(world.root)
    with pytest.raises(SystemExit, match=message):
        world.prepare(**kw)
    assert files(world.root) == before and not world.step.exists()
    text = capsys.readouterr().out
    assert "=== D." not in text or "FAIL" in text
    return text


@pytest.mark.parametrize("run, group, metric", [
    ("v2_mmr_0.85", "all", "NDCG@10"), ("v2_mmr_0.85", "cold", "Recall@10"), (OLD, "all", "Recall@10"),
    (OLD, "cold", "NDCG@10")])
def test_prepare_stops_if_a_number_of_step_5a_is_not_repeated(world, capsys, run, group, metric):
    path = world.root / "reports/v2/variety.csv"
    t = pd.read_csv(path)
    row = (t["kind"] == "result") & (t["run"] == run) & (t["item_group"] == group) & (t["metric"] == metric)
    assert row.sum() == 1
    t.loc[row, "value"] += 0.0002
    t.to_csv(path, index=False)
    text = prepare_stops(world, capsys, "not every check passed")
    assert text.count("TOO FAR") == 1 and "FAIL  rehearsal: both systems" in text
    t.loc[row, "value"] = np.nan                                   # a missing number never passes
    t.to_csv(path, index=False)
    prepare_stops(world, capsys, "not every check passed")


def test_prepare_looks_for_the_step_5a_table_in_artifacts_first(world, capsys):
    folder = world.v2 / "reports"
    folder.mkdir(exist_ok=True)
    (folder / "variety.csv").write_bytes((world.root / "reports/v2/variety.csv").read_bytes())
    (world.root / "reports/v2/variety.csv").write_text("broken")
    world.prepare()
    assert f"Step 5a results: {folder.relative_to(world.root)}" in capsys.readouterr().out


@pytest.mark.parametrize("where", ["config", "step 5a"])
def test_prepare_stops_if_lambda_is_wrong(world, capsys, where):
    if where == "config":
        v2 = yaml.safe_load((world.root / "v2.yaml").read_text())
        v2["v2"]["step5c"]["mmr_lambda"] = 0.9
        (world.root / "v2.yaml").write_text(yaml.safe_dump(v2))
    else:
        (world.v2 / "step5a" / "variety_choice.json").write_text('{"lambda": 0.7}')
    assert "=== A." not in prepare_stops(world, capsys, "step 5a picked lambda")


@pytest.mark.parametrize("name, message", [
    (f"v2/step3b/ranker_mix_4_seed{SEEDS[1]}.json", "missing or damaged"),
    ("final/two_tower_T1.pt", "not a readable"), ("v2/step3a", "no saved text vectors"),
    ("v2/step3b/top100_avg_mix_4.npz", "missing or unreadable"),
    ("v2/step5a/variety_choice.json", "missing or unreadable"), ("ranked_T1.parquet", "missing or unread")])
def test_prepare_stops_if_a_file_is_missing(world, capsys, name, message):
    path = world.root / "artifacts" / name
    if path.is_dir():
        for p in path.iterdir():
            p.unlink()
    else:
        path.unlink()
    if "two_tower" in name:                                        # and its fallback
        (world.root / "artifacts" / "tuning" / toy.RUN / "two_tower_T1.pt").unlink()
    prepare_stops(world, capsys, message)


def test_prepare_stops_if_the_order_before_mmr_is_another_one(world, capsys):
    change_npz(world.old / "top100_avg_mix_4.npz", nothing_found)
    assert "FAIL  rehearsal: the order before MMR" in prepare_stops(world, capsys, "not every check")


def test_prepare_stops_with_uncommitted_changes(world, capsys, monkeypatch):
    monkeypatch.setattr(cf.ft, "git_state", lambda repo: ("abc", True))
    prepare_stops(world, capsys, "uncommitted changes", commit=None)


def test_prepare_stops_if_the_number_of_people_is_wrong(world, capsys):
    assert "FAIL" in prepare_stops(world, capsys, "not every check passed", expect_check=21_792)


@pytest.mark.parametrize("name", ["confirmation.json", "scoring_started.json"])
def test_prepare_stops_after_the_scoring_was_started(ready, name):
    (ready.step / name).write_text("{}")
    before = files(ready.root)
    with pytest.raises(SystemExit, match="already scored"):
        ready.prepare()
    assert files(ready.root) == before


def test_a_crash_while_saving_leaves_no_old_manifest(ready, monkeypatch):
    real = type(ready.step).write_bytes

    def broken(path, content):
        if path.name == f"top100_{NEW}.npz":
            raise OSError("disk full")
        return real(path, content)
    monkeypatch.setattr(type(ready.step), "write_bytes", broken)
    with pytest.raises(OSError, match="disk full"):
        ready.prepare()
    assert not (ready.step / "manifest.json").exists()
    with pytest.raises(SystemExit, match="Run --prepare first"):
        ready.score()


def test_prepare_notices_a_file_that_was_not_saved_correctly(ready, monkeypatch, capsys):
    real = type(ready.step).write_bytes
    monkeypatch.setattr(type(ready.step), "write_bytes", lambda path, content: real(
        path, b"" if path.name == "people.json" else content))
    with pytest.raises(SystemExit, match="do not hold what was just written"):
        ready.prepare()
    assert "FAIL  the saved files were read back" in capsys.readouterr().out
    assert not (ready.step / "manifest.json").exists()


# ---------------------------------------------------------------------- the checks on the lists
def list_checks(change=None, choose=("x",), users=("a", "b", "c")):
    lists = {NEW: np.array([[0, 1, 2], [3, 4, 0], [1, 0, -1]])}
    tt = np.array([[0, 1], [3, 4], [1, 0]])
    made = {"two_tower": tt, "old_two_tower": tt[:, ::-1].copy()}  # another order is fine
    if change:
        change(lists[NEW], made)
    people = {"user_ids": list(users), "seen": {"a": {"i5", "no meta"}, "b": {"i1"}}}
    catalog = np.array([True] * 5 + [False])
    checks = cf.check_lists(lists, made, people, list(choose), catalog, {f"i{j}": j for j in range(6)}, 3)
    return [ok for _, ok in checks]


def test_the_checks_on_the_lists():
    def put(row, col, item):
        return lambda recs, made: recs.__setitem__((row, col), item)
    good = [True] * 6
    assert list_checks() == good
    assert list_checks(put(0, 2, 1)) == [True, True, False, True, True, True]       # twice
    assert list_checks(put(1, 2, 1)) == [True, True, True, False, True, True]       # b had it
    assert list_checks(put(1, 2, 5)) == [True, True, True, True, False, True]       # not in the catalog
    assert list_checks(put(0, 2, 5)) == [True, True, True, False, False, True]
    assert list_checks(choose=("b",)) == [True, False, True, True, True, True]
    assert list_checks(users=("a", "b", "b"))[0] is False
    assert list_checks(lambda recs, made: made["two_tower"].__setitem__((0, 0), 4)) == [*good[:5], False]


# ---------------------------------------------------------------------- --score stops
def score_stops(world, capsys, message, **kw):
    before = files(world.root)
    with pytest.raises(SystemExit, match=message):
        world.score(**kw)
    assert files(world.root) == before                             # no marker and no result either
    assert "NDCG" not in capsys.readouterr().out


@pytest.mark.parametrize("name", [
    f"{STEP}/top100_{OLD}.npz", f"{STEP}/top100_{NEW}.npz", f"{STEP}/top100_{POP}.npz",
    f"{STEP}/people.json", "default.yaml", "final.yaml", "v2.yaml", "interim/interactions.parquet",
    "interim/items.parquet", "artifacts/cutoffs.json"])
@pytest.mark.parametrize("how", ["changed", "missing"])
def test_score_stops_if_a_file_it_depends_on_changed(ready, capsys, name, how):
    path = ready.root / name
    if how == "missing" and name in ("final.yaml", "v2.yaml"):
        path.unlink()
        with pytest.raises(FileNotFoundError):                     # the settings are read first
            ready.score()
        return
    if how == "missing":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    score_stops(ready, capsys, f"missing or changed after --prepare: .*{path.name}")


def test_score_needs_no_model_and_no_text_vectors(ready):
    """Large files on Google Drive sometimes end up empty. Scoring does not use these."""
    art = ready.root / "artifacts"
    man = json.loads((ready.step / "manifest.json").read_text())
    gone = [n for n in man["record_only"] if not n.startswith("features/") and "step5c" not in n]
    assert {"final/two_tower_T1.pt", "ranked_T1.parquet", "v2/step3a/text_embeddings.npy",
            "v2/step3b/ranker_mix_4_seed101.json"} <= set(gone)
    for j, name in enumerate(n for n in gone if (art / n).exists()):
        (art / name).unlink() if j % 2 else (art / name).write_bytes(b"")
    ready.score()
    assert (ready.step / "confirmation.json").exists()


def test_score_stops_without_a_manifest_or_with_a_damaged_one(ready, capsys):
    path = ready.step / "manifest.json"
    path.write_text(path.read_text()[:50])
    score_stops(ready, capsys, "manifest.json is unreadable")
    path.unlink()
    score_stops(ready, capsys, "Run --prepare first")


def test_score_stops_with_uncommitted_changes(ready, capsys, monkeypatch):
    monkeypatch.setattr(cf.ft, "git_state", lambda repo: ("abc", True))
    score_stops(ready, capsys, "uncommitted changes", commit=None)


def test_score_stops_if_the_product_numbers_do_not_fit(ready, capsys):
    path = ready.root / "artifacts/features/item_index.json"
    index = json.loads(path.read_text())
    index["i00"], index["i01"] = index["i01"], index["i00"]
    path.write_text(json.dumps(index))
    score_stops(ready, capsys, "item_index.json does not fit")


def test_the_second_score_stops(ready, capsys):
    ready.score()
    capsys.readouterr()
    score_stops(ready, capsys, "already scored")


@pytest.mark.parametrize("where", ["second look", "second csv", "summary"])
def test_after_a_crash_the_same_lists_are_scored_again(ready, monkeypatch, capsys, frozen, where):
    def crash(*a, **kw):
        raise OSError("crash")
    with monkeypatch.context() as mp:
        if where == "second look":
            mp.setattr(cf, "any_review_targets", crash)
        elif where == "summary":
            mp.setattr(cf, "print_summary", crash)
        else:
            real = pd.DataFrame.to_csv
            mp.setattr(pd.DataFrame, "to_csv", lambda t, path, **kw: (
                crash() if path.as_posix().startswith("reports") else real(t, path, **kw)))
        with pytest.raises(OSError, match="crash"):
            ready.score()
    first = capsys.readouterr().out
    assert (ready.step / "scoring_started.json").exists()
    assert not (ready.step / "confirmation.json").exists()
    assert (ready.step / "confirmation.csv").exists() == (where != "second look")    # the copy is first
    with pytest.raises(SystemExit, match="already scored"):        # no new lists after the first number
        ready.prepare()
    marker = (ready.step / "scoring_started.json").read_bytes()
    out = ready.score()
    second = capsys.readouterr().out
    assert first.split("=== Decision")[0] == second.split("=== Decision")[0]
    assert (ready.step / "scoring_started.json").read_bytes() == marker
    assert files(ready.step).items() >= {ready.step / p.name: h for p, h in files(frozen.step).items()}.items()
    assert out["result"]["confirmation_csv_sha256"] == cf.ft.sha256(ready.root / "reports/v2/confirmation.csv")


# ---------------------------------------------------------------------- the second look
def test_the_second_look_counts_every_review_in_the_window():
    rows = [("a", "i0", 199, 5, True), ("a", "i1", 200, 1, True), ("a", "i2", 299, 5, False),
            ("a", "i3", 300, 5, True), ("a", "i4", 250, np.nan, False), ("a", "i5", 250, 5, True),
            ("b", "i1", 250, 5, True), ("c", "i1", 250, 2, True), ("d", "i1", 199, 5, True)]
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "rating", "verified"])
    inter["label"] = ((inter["rating"] >= 4) & inter["verified"]).astype(int)
    items = pd.DataFrame({"item_id": [f"i{j}" for j in range(6)], "has_meta": [True] * 5 + [False]})
    index = {f"i{j}": j for j in range(5)}
    assert cf.any_review_targets(inter, items, index, toy.CUT, ["b", "a", "d"]) == [{1}, {1, 2, 4}, set()]


def test_the_second_look_keeps_the_people_and_all_liked_products(ready):
    out = ready.score()
    liked, wide = out["prep"]["targets"], out["second_targets"]
    assert len(liked) == len(wide) and all(a <= b for a, b in zip(liked, wide))
    assert sum(map(len, wide)) > sum(map(len, liked))              # label 0 reviews are counted now
    t = out["table"]
    n = t[(t["kind"] == "result") & (t["item_group"] == "all")].groupby("correct_is")["n_users"].unique()
    assert n["liked"].tolist() == n["any_review"].tolist() == [len(liked)]


# ---------------------------------------------------------------------- decision rule
NAN = np.nan


def diffs(overall, cold, **changes):
    rows = []
    for group, ci in (("all", overall), ("cold", cold), ("warm", (-0.3, -0.2, -0.1))):
        if ci is not None:
            rows.append((NEW, OLD, group, "NDCG@10", 5000, *ci))
        rows += [(NEW, OLD, group, "Recall@10", 5000, NAN, NAN, NAN),          # these must be ignored
                 (NEW, POP, group, "NDCG@10", 5000, -0.2, -0.3, -0.1)]
    return pd.DataFrame(rows, columns=["run", "against", "item_group", "metric", "n_users", "value",
                                       "ci_lo", "ci_hi"])


UP, SAME, DOWN = (0.002, 0.001, 0.003), (0.0, -0.001, 0.001), (-0.002, -0.003, -0.001)


@pytest.mark.parametrize("overall, cold, confirmed", [
    (UP, SAME, True), (UP, UP, True),
    (UP, (-0.001, -0.002, 0.0), True),                             # 0 is in the CI: not clearly lower
    (SAME, SAME, False), (SAME, UP, False),                        # overall not clear
    ((0.001, 0.0, 0.002), SAME, False),                            # 0 is not above 0
    (DOWN, UP, False),                                             # overall lower
    (UP, DOWN, False), (DOWN, DOWN, False),                        # cold clearly lower
    ((NAN, NAN, NAN), SAME, False), (UP, (NAN, NAN, NAN), False),  # a missing number
    ((NAN, 0.001, 0.003), SAME, False), ((0.002, 0.001, NAN), SAME, False), (UP, (0.0, NAN, 0.001), False),
    (None, SAME, False), (UP, None, False)])
def test_decision_rule(overall, cold, confirmed):
    decision, why = cf.decide(diffs(overall, cold), 10)
    assert decision == ("CONFIRMED" if confirmed else "NOT CONFIRMED")
    assert sum("PASS" in w for w in why) == 2 if confirmed else any("FAIL" in w for w in why)
    missing = [ci is None or np.isnan(ci).any() for ci in (overall, cold)]
    assert ["a number is missing" in w for w in why] == missing


def test_what_got_worse():
    d = diffs(UP, DOWN).query("metric == 'NDCG@10' and against == @OLD").assign(kind="difference")
    small = d.iloc[[1]].assign(metric="Recall@10", value=-0.001, ci_hi=0.001, n_users=900)
    top = pd.DataFrame([{"kind": "top10", "metric": m, "run": r, "value": v} for m, a, b in (
        ("distinct_leaf", 5, 6), ("cold_share", 0.2, 0.1), ("coverage", 0.1, 0.1))
        for r, v in ((OLD, a), (NEW, b))])
    t = pd.concat([small, d, top])
    t["unstable"] = t["n_users"] < 1000
    lines = cf.what_got_worse(t, 10)
    assert [x.split(":")[0] for x in lines] == [
        "NDCG@10 for brand-new products is clearly lower", "NDCG@10 for warm products is clearly lower",
        "Recall@10 for brand-new products is lower, but this may be chance",
        "The share of brand-new products in the top 10 is lower"]
    assert "UNSTABLE: only 900 people" in lines[2] and "UNSTABLE" not in lines[0]


# ---------------------------------------------------------------------- settings
def real_cfg():
    return load_v2_config(cf.tw.load_final())


def test_the_real_settings():
    cfg = real_cfg()
    assert cfg["v2"]["step5c"] == {"mmr_lambda": 0.85, "score_tol": 0.0001, "relevance_people": 200}
    cf.check_settings(cfg)
    choose, check = choose_and_check_groups([str(j) for j in range(cf.cm.EXPECTED_USERS)],
                                            cfg["v2"]["choose_frac"], cfg["seed"])
    assert check.sum() == cf.EXPECTED_CHECK_USERS == 21_792 and not (choose & check).any()
    assert {k: v for k, v in cfg.items() if k != "v2"} == cf.tw.load_final()


@pytest.mark.parametrize("wrong", [{"mmr_lambda": 0}, {"mmr_lambda": 1.1}, {"score_tol": 0},
                                   {"relevance_people": 0}])
def test_wrong_settings(wrong):
    cfg = real_cfg()
    cfg["v2"]["step5c"] |= wrong
    with pytest.raises(ValueError, match="step5c"):
        cf.check_settings(cfg)


def test_no_test_window_option_and_exactly_one_mode():
    opts = {o for a in cf.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--prepare", "--score", "--interim", "--artifacts", "--reports"}
    assert (cf.WINDOW, cf.CUT) == ("validation", "T1")
    for args in ([], ["--prepare", "--score"]):
        with pytest.raises(SystemExit):
            cf.parser().parse_args(args)
