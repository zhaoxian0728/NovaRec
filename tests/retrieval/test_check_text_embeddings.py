"""scripts/retrieval/check_text_embeddings.py on toy data (no real files, CPU, a fake language model).

The toy step 1b files are made once by the real step 1b script, then copied for each test.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.retrieval import check_text_embeddings as ct

from novarec.config import ROOT
from novarec.eval.user_groups import choose_and_check_groups
from novarec.models.content_knn import ContentKNN
from novarec.v2_config import load_v2_config
from tests.data.test_text_embeddings import FakeModel, never
from tests.ranking.test_compare_list_lengths import DOWN, NAN, SAME, SIZES, UP, version_1
from tests.ranking.test_compare_pair_methods import step_1b
from tests.retrieval import test_train_windows as toy
from tests.retrieval.test_check_candidate_mix import files

__all__ = ["step_1b", "version_1"]                                 # fixtures, used by name below
TFIDF, EMBED, GO, STOP = ct.TFIDF, ct.EMBED, ct.GO, ct.STOP
SETTINGS = {"text_model": "fake/model", "max_word_pieces": 5, "batch_size": 8, "mix_share": 0.25}
STEP_3A = "artifacts/v2/step3a"
NEW_FILES = {"reports/v2/text_embeddings.csv", "reports/v2/text_embeddings_mix.csv",
             f"{STEP_3A}/text_embeddings.npy", f"{STEP_3A}/text_embeddings.json",
             f"{STEP_3A}/text_embeddings_choice.json"}


@pytest.fixture
def world(step_1b, tmp_path, monkeypatch):
    source, cfg = step_1b
    root = tmp_path / "w"
    shutil.copytree(source, root)
    monkeypatch.chdir(root)
    words = ["tent", "shoes", "ball", "rod", "mat", "helmet", "rope"]
    path = root / "interim" / "items.parquet"
    items = pd.read_parquet(path)
    items["title"] = [f"{words[j % 7]} number{j}" if j != 3 else "" for j in range(len(items))]
    items["features"] = [words[j % 5] if j != 3 else "" for j in range(len(items))]
    items["description"] = [f"good {words[j % 3]} for sport" if j % 2 == 0 else ""
                            for j in range(len(items))]
    items.sample(frac=1, random_state=0).to_parquet(path)          # another row order

    def settings(list_sizes=SIZES, **step3a):
        v2 = yaml.safe_load((source / "v2.yaml").read_text())
        v2["v2"] |= {"list_sizes": list_sizes, "step3a": {**SETTINGS, **step3a}}
        (root / "v2.yaml").write_text(yaml.safe_dump(v2))
    settings()

    def go(**kw):
        return ct.run("interim", "artifacts", cfg=cfg, **{
            "final_path": root / "final.yaml", "v2_path": root / "v2.yaml",
            "published": root / "published", "expect_users": None, "expect_knn": None,
            "load_model": FakeModel(), **kw})
    go.root, go.cfg, go.settings = root, cfg, settings
    return go


# ---------------------------------------------------------------------- end to end
def test_writes_only_the_step_3a_files(world, capsys):
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world()
    text = capsys.readouterr().out
    after = files(world.root)
    assert {p: after[p] for p in before} == before                 # all older files unchanged
    assert files(*repo) == repo_before
    assert {p.relative_to(world.root).as_posix() for p in set(after) - set(before)} == NEW_FILES

    csv = pd.read_csv(world.root / "reports/v2/text_embeddings.csv")
    old = pd.read_csv(world.root / "reports/v2/list_length.csv")
    assert list(csv.columns) == list(old.columns)
    assert not csv.duplicated(["kind", "run", "against", "item_group", "metric"]).any()
    assert list(csv["run"].unique()) == [TFIDF, EMBED] and set(csv["user_group"]) == {"choose"}
    diff = csv[csv["kind"] == "difference"]
    assert set(zip(diff["run"], diff["against"])) == {(EMBED, TFIDF)}
    for kind in ("result", "difference"):
        assert set(csv.loc[csv["kind"] == kind, "metric"]) == {"Recall@100", "Recall@10", "NDCG@10"}
        assert {"all", "cold", "longtail", "warm"} <= set(csv.loc[csv["kind"] == kind, "item_group"])
    counts = csv[csv["kind"] == "count"].set_index(["run", "item_group", "metric"])["value"]
    for name in (TFIDF, EMBED):                                    # counted again by hand
        found = missed = 0
        for mine, tt, target in zip(out["recs"][name], out["tt"], out["prep"]["targets"]):
            found += len(target & set(mine[:100]))
            missed += len((target & set(mine[:100])) - set(tt[:100]))
        assert counts[(name, "all", "correct_in_top100")] == found > 0
        assert counts[(name, "all", "correct_in_top100_missed_by_two_tower")] == missed

    choice = json.loads((world.root / STEP_3A / "text_embeddings_choice.json").read_text())
    assert choice == out["choice"] and choice["git_commit"] and choice["decision"] in {GO, STOP}
    assert choice["settings"]["step3a"] == SETTINGS and len(choice["why"]) == 2
    assert choice["text_vectors"]["model_version"] == "abc123"
    assert "1 products have empty text" in text and "=== Summary in plain words" in text
    assert text.index("=== D. Decision rule") < text.index("=== E. Information only")
    assert "test window" not in text and "T2" not in text


def test_only_the_vectors_change(world):
    """Both models are ContentKNN on the same data; only `content` differs."""
    out = world()
    root = world.root / "artifacts"
    inter, items = (pd.read_parquet(f"interim/{x}.parquet") for x in ("interactions", "items"))
    index = json.loads((root / "features/item_index.json").read_text())
    for name, path in ((TFIDF, "features/T1/content.npy"), (EMBED, "v2/step3a/text_embeddings.npy")):
        knn = ContentKNN().fit(inter[inter["ts"] < toy.CUT["T1"]], items, cutoffs=toy.CUT,
                               window="T1", item_index=index, content=np.load(root / path))
        prep = out["prep"]
        for key, k in (("recs", 100), ("longer", max(SIZES))):
            assert np.array_equal(out[key][name], knn.recommend(prep["user_ids"], k, prep["seen"]))
    assert not np.array_equal(out["longer"][TFIDF], out["longer"][EMBED])


def test_second_run_uses_the_saved_vectors_without_gpu_or_model(world, capsys, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    first = world()
    before = files(world.root)
    capsys.readouterr()
    for load_model in (never, None):                               # None = the real model
        second = world(load_model=load_model)
        assert "Used the saved vectors in" in capsys.readouterr().out
        assert second["choice"] == first["choice"]
        assert files(world.root) == before


def test_check_group_never_influences_any_output(world, capsys):
    """Give the check users other correct products in the input file: nothing shown may change."""
    world(published=None)                                          # makes the vectors
    capsys.readouterr()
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
def stops(world, message, **kw):
    before = files(world.root)
    with pytest.raises(SystemExit, match=message):
        world(**kw)
    assert files(world.root) == before


def test_no_gpu_stops_before_loading(world, capsys, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    stops(world, "no GPU found", load_model=None)
    assert "=== A." not in capsys.readouterr().out


def test_only_one_saved_file_stops_before_loading(world, capsys):
    world()
    (world.root / STEP_3A / "text_embeddings.json").unlink()
    capsys.readouterr()
    stops(world, r"delete this one file by hand: text_embeddings.npy in artifacts/v2/step3a/")
    assert "=== A." not in capsys.readouterr().out


def test_changed_text_or_setting_stops(world, capsys):
    world()
    world.settings(max_word_pieces=6)
    stops(world, "max_word_pieces: saved 5, now 6", load_model=never)
    world.settings()
    path = world.root / "interim" / "items.parquet"
    items = pd.read_parquet(path)
    items.loc[items["item_id"] == "i04", "title"] = "another title"
    items.to_parquet(path)
    capsys.readouterr()
    stops(world, "texts_sha256", load_model=never)
    assert "=== C." not in capsys.readouterr().out


def test_a_missing_step_1b_file_stops(world):
    (world.root / "artifacts/v2/step1b/top100_4.npz").unlink()
    stops(world, "Step 3a needs the files of step 1b")
    assert not (world.root / STEP_3A).exists()


def test_version_1_check_covers_all_validation_users(world, monkeypatch):
    seen = []
    monkeypatch.setattr(ct.cm, "check_knn", lambda knn, prep, cfg, exp: seen.append(
        (len(prep["user_ids"]), exp)))
    out = world(expect_knn={"all": 0.5})
    n_choose = len(out["prep"]["user_ids"])
    assert seen[0][0] > n_choose and seen[0][1] == {"all": 0.5}
    monkeypatch.undo()
    monkeypatch.chdir(world.root)
    stops(world, "ContentKNN Recall@100", expect_knn={"all": 9.0})


@pytest.mark.parametrize("wrong, message", [
    ({"mix_share": 0}, "mix_share"), ({"mix_share": 1.5}, "mix_share"), ({"list_sizes": [4, 9]}, "at least 9")])
def test_wrong_settings(world, wrong, message):
    world.settings(**wrong)
    with pytest.raises(ValueError, match=message):
        world()


def test_the_real_settings():
    base = ct.tw.load_final()
    cfg = load_v2_config(base)
    assert cfg["v2"]["step3a"] == {
        "text_model": "sentence-transformers/all-MiniLM-L6-v2", "max_word_pieces": 256,
        "batch_size": 256, "mix_share": 0.25}
    ct.check_settings(cfg)
    assert {k: v for k, v in cfg.items() if k != "v2"} == base


# ---------------------------------------------------------------------- examples
def test_nearest():
    knn = ContentKNN()
    knn.content = np.array([[1, 0], [0.8, 0.6], [0, 1], [0, 0], [1, 0]], dtype=np.float32)
    knn.catalog_idx = np.array([2, 0, 1])                          # 4 is not in the catalog
    knn.catalog_vecs = knn.content[knn.catalog_idx]
    assert [i for i, _ in ct.nearest(knn, 0, 3)] == [1, 2]         # never the product itself
    assert ct.nearest(knn, 0, 1) == [(1, pytest.approx(0.8))]
    assert ct.nearest(knn, 3, 3) == []                             # no vector


def test_examples_are_cold_products_of_the_validation_catalog(world, capsys):
    world()
    text = capsys.readouterr().out
    text = text[text.index("=== B."):text.index("=== C.")]
    shown = [line.split()[2] for line in text.splitlines() if line.startswith("* ")]
    assert sorted(shown) == ["number15", "number16", "number17"]   # first seen between T1 and T2
    assert "number18" not in text and "number19" not in text       # not in the catalog
    assert text.count("old vectors:") == text.count("new vectors:") == 3


# ---------------------------------------------------------------------- part E
def test_mix_repeats_step_1a_with_both_second_lists(world, capsys):
    out = world()
    text = capsys.readouterr().out
    t = pd.read_csv(world.root / "reports/v2/text_embeddings_mix.csv")
    assert not any("knn" in c.lower() for c in t.columns) and set(t["user_group"]) == {"choose"}
    assert "ContentKNN" not in text[text.index("=== E."):text.index("=== Summary")]
    assert sorted(set(zip(t["second_list"], t["second_share"], t["list_size"]))) == [
        (name, s, n) for name in (EMBED, TFIDF) for s in (0.0, 0.25) for n in SIZES]
    t = t.set_index(["second_list", "second_share", "list_size", "item_group"]).sort_index()
    a, b = t.loc[(TFIDF, 0.0)], t.loc[(EMBED, 0.0)]
    pd.testing.assert_frame_equal(a, b)                            # the Two-Tower alone
    for name in (TFIDF, EMBED):
        merged = ct.cm.merge_lists(out["tt"], out["longer"][name], 8, 0.25)
        found = sum(len(x & set(r)) for x, r in zip(out["prep"]["targets"], merged))
        assert t.loc[(name, 0.25, 8, "all"), "correct_found"] == found


def test_part_e_never_changes_the_decision(world, monkeypatch):
    first, real = world()["choice"], ct.mix_table
    monkeypatch.setattr(ct, "mix_table", lambda *a: real(*a).assign(
        diff=9.0, diff_lo=9.0, diff_hi=9.0))
    second = world()["choice"]
    assert (first["decision"], first["why"]) == (second["decision"], second["why"])


# ---------------------------------------------------------------------- decision rule
def decide(drop=(), **groups):
    """groups: item group -> CI of the Recall@100 difference; SAME unless given."""
    rows = []
    for g in ("all", "cold", "longtail", "warm"):
        lo, hi = groups.get(g, SAME)
        if g not in drop:
            rows.append((g, "Recall@100", (lo + hi) / 2, lo, hi))
        rows += [(g, "Recall@10", -0.5, -0.6, -0.4), (g, "NDCG@10", 0.5, 0.4, 0.6)]    # ignored
    return ct.go_to_step_3b(pd.DataFrame(rows, columns=["item_group", "metric", "value", "ci_lo",
                                                        "ci_hi"]), 100)


@pytest.mark.parametrize("case, decision", [
    ({"cold": UP}, GO),                                            # only cold better
    ({"longtail": UP}, GO),                                        # only long-tail better
    ({"cold": UP, "longtail": UP, "all": UP}, GO),
    ({}, STOP),                                                    # neither
    ({"all": UP}, STOP), ({"warm": UP}, STOP),
    ({"cold": (0.0, 0.002)}, STOP),                                # 0 is not above 0
    ({"cold": UP, "all": DOWN}, STOP),                             # one group clearly lower
    ({"cold": UP, "longtail": DOWN}, STOP), ({"longtail": UP, "cold": DOWN}, STOP),
    ({"longtail": UP, "all": DOWN}, STOP),
    ({"cold": UP, "all": (-0.002, 0.0)}, GO),                      # 0 in the CI: no clear drop
    ({"cold": UP, "warm": DOWN}, GO),                              # warm is not part of the rule
    ({"cold": NAN}, STOP), ({"cold": NAN, "longtail": UP}, STOP),  # a missing number never passes
    ({"longtail": NAN, "cold": UP}, STOP), ({"all": NAN, "cold": UP}, STOP),
    ({"cold": (0.001, np.nan)}, STOP), ({"cold": UP, "all": (np.nan, 0.002)}, STOP),
    ({"cold": UP, "drop": ("longtail",)}, STOP), ({"longtail": UP, "drop": ("cold",)}, STOP),
])
def test_decision_rule(case, decision):
    got, why = decide(**case)
    assert got == decision and len(why) == 2
    assert any("FAIL" in w for w in why) == (decision == STOP)
    missing = "drop" in case or any(np.isnan(x).any() for x in case.values())
    assert any("a number is missing" in w for w in why) == missing


def test_no_test_window_option():
    opts = {o for a in ct.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--interim", "--artifacts", "--reports"}
    assert (ct.WINDOW, ct.CUT) == ("validation", "T1")
