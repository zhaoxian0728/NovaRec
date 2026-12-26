"""scripts/ranking/compare_text_vectors.py on toy data (no real files, CPU, a fake language model).

The toy files of steps 1b, 2a, 2b and 3a are made once by the real scripts, then copied for each test.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scripts.ranking import compare_averaged_rankers as av
from scripts.ranking import compare_cooccurrence as cc
from scripts.ranking import compare_list_lengths as cl
from scripts.ranking import compare_text_vectors as tv
from scripts.retrieval import check_text_embeddings as ct
from xgboost import XGBRanker

from novarec.config import ROOT
from novarec.data import split
from novarec.eval.user_groups import choose_and_check_groups
from novarec.models.content_knn import ContentKNN
from novarec.ranking.features import FEATURE_COLS
from novarec.ranking.text_clues import EMBED_COLS, TextClues
from novarec.ranking.xgb_ranker import feature_importance
from novarec.v2_config import load_v2_config
from tests.data.test_text_embeddings import FakeModel
from tests.ranking.test_compare_averaged_rankers import SEEDS, change_npz, nothing_found, step_2a
from tests.ranking.test_compare_list_lengths import DOWN, NAN, SAME, UP, version_1
from tests.ranking.test_compare_pair_methods import step_1b
from tests.retrieval import test_train_windows as toy
from tests.retrieval.test_check_candidate_mix import files
from tests.retrieval.test_check_text_embeddings import SETTINGS as STEP_3A_SETTINGS

__all__ = ["step_1b", "step_2a", "version_1"]                      # fixtures, used by name below
V1, OLD, TEXT, MIX = tv.VERSION_1, "avg_cooc_4", "avg_text_4", "avg_mix_4"
STEP = "artifacts/v2/step3b"
N, FIRST = 4, 3                                                    # lists of 4: 3 Two-Tower + 1 text


@pytest.fixture(scope="module")
def step_3a(step_2a):
    """Everything steps 1b, 2a, 2b and 3a save, plus the settings of step 3b."""
    root, cfg = step_2a
    v2 = yaml.safe_load((root / "v2.yaml").read_text())
    v2["v2"] |= {"step3a": STEP_3A_SETTINGS, "step3b": {"text_share": 0.25}}
    (root / "v2.yaml").write_text(yaml.safe_dump(v2))
    paths = (str(root / "interim"), str(root / "artifacts"), str(root / "reports" / "v2"))
    kw = {"cfg": cfg, "final_path": root / "final.yaml", "v2_path": root / "v2.yaml",
          "published": root / "published", "expect_users": None}
    av.run(*paths, **kw)
    words = ["tent", "shoes", "ball", "rod", "mat", "helmet", "rope"]
    items = pd.read_parquet(root / "interim" / "items.parquet")
    items["title"] = [f"{words[j % 7]} number{j}" if j != 3 else "" for j in range(len(items))]
    items["features"] = [words[j % 5] if j != 3 else "" for j in range(len(items))]
    items["description"] = ""
    items.to_parquet(root / "interim" / "items.parquet")
    ct.run(*paths, expect_knn=None, load_model=FakeModel(), **kw)
    return root, cfg


@pytest.fixture
def world(step_3a, tmp_path, monkeypatch):
    source, cfg = step_3a
    root = tmp_path / "w"
    shutil.copytree(source, root)
    monkeypatch.chdir(root)

    def go(**kw):
        return tv.run("interim", "artifacts", cfg=cfg, **{
            "final_path": root / "final.yaml", "v2_path": root / "v2.yaml",
            "published": root / "published", "expect_users": None, **kw})
    go.root, go.v2 = root, root / "artifacts" / "v2"
    go.cfg = load_v2_config(tv.tw.load_final(root / "final.yaml", cfg), root / "v2.yaml")
    go.saved = go.v2 / "step2b" / f"top100_{OLD}.npz"
    go.tower = go.v2 / "models" / "two_tower_T0.pt"
    return go


def load_data(world):
    """The same `data` as in the script."""
    inter, items, cutoffs, index, feats = tv.cl.rm.load_inputs("interim", "artifacts")
    return {"inter": inter[inter["ts"] < cutoffs["T2"]], "items": items,
            "content": {w: np.load(f"{feats}/{w}/content.npy") for w in ("T0", "T1")},
            "common": {"cutoffs": cutoffs, "item_index": index, "seed": world.cfg["seed"],
                       "features_dir": feats}}


def models(world, data, w):
    """(Two-Tower, clues, old ContentKNN) as of w, made from data as the script does."""
    common = data["common"]
    if w == "T0":
        tower = tv.load_t0_tower(data, world.cfg, world.v2 / "models")
    else:
        tower, _ = tv.cm.load_two_tower(data["inter"], data["items"], common, world.cfg,
                                        world.root / "artifacts")
    vectors = np.load(world.v2 / "step3a" / "text_embeddings.npy")
    return (tower, TextClues(vectors, data["inter"], data["items"], window=w, **common),
            ContentKNN().fit(data["inter"], data["items"], window=w, **common))


# ---------------------------------------------------------------------- end to end
def test_writes_only_the_step_3b_files(world, capsys, monkeypatch):
    trained, train = [], tv.train_ranker

    def spy(table, cfg, feature_cols):
        model, info = train(table, cfg, feature_cols=feature_cols)
        trained.append((cfg["seed"], len(feature_cols), info["holdout_user_ids"], id(table),
                        cfg["ranker"]["params"]))
        return model, info
    monkeypatch.setattr(tv, "train_ranker", spy)
    monkeypatch.setattr("novarec.models.two_tower.TwoTower._train", None)      # never trained
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world()
    text = capsys.readouterr().out
    after = files(world.root)
    assert {p: after[p] for p in before} == before                 # all older files unchanged
    assert files(*repo) == repo_before
    new = {p.relative_to(world.root).as_posix() for p in set(after) - set(before)}
    assert new == {
        "reports/v2/text_vectors.csv", "reports/v2/text_vectors_seeds.csv",
        "reports/v2/text_vectors_lists.csv", f"{STEP}/text_vectors_choice.json",
        f"{STEP}/candidates_mix_T0.parquet", f"{STEP}/candidates_mix_T1.parquet",
        f"{STEP}/top100_{TEXT}.npz", f"{STEP}/top100_{MIX}.npz",
        *(f"{STEP}/ranker_{r}_seed{s}.json" for r in ("text_4", "mix_4") for s in SEEDS)}

    # cooc and text: one table and the same hold-out people per seed
    assert [t[:2] for t in trained] == [(s, m) for s in SEEDS for m in (16, 18, 18)]
    assert all(t[4] == world.cfg["ranker"]["params"] for t in trained)
    for a, b, c in zip(trained[::3], trained[1::3], trained[2::3]):
        assert a[2:4] == b[2:4] and c[3] != a[3]

    # the main table: same layout as step 2b, and the old runs keep their numbers
    csv = pd.read_csv(world.root / "reports/v2/text_vectors.csv")
    old = pd.read_csv(world.root / "reports/v2/averaged_rankers.csv")
    assert list(csv.columns) == list(old.columns)
    assert not csv.duplicated(["kind", "run", "against", "item_group", "metric"]).any()
    assert list(csv["run"].unique()) == ["two_tower", V1, OLD, TEXT, MIX]
    assert set(csv["user_group"]) == {"choose"} and csv["unstable"].all()
    pairs = csv.loc[csv["kind"] == "difference", ["run", "against"]].drop_duplicates()
    assert list(map(tuple, pairs.to_numpy())) == [(TEXT, V1), (TEXT, OLD), (MIX, V1), (MIX, OLD),
                                                  (MIX, TEXT)]
    key = ["kind", "run", "item_group", "metric"]
    a, b = (t[t["kind"] != "difference"].set_index(key)["value"] for t in (csv, old))
    b = b[b.index.get_level_values("run").isin(["two_tower", V1, OLD])]
    assert len(b) > 0 and np.allclose(a.loc[b.index], b, equal_nan=True)

    # products from outside the Two-Tower's first 3, counted by hand
    late = total = 0
    for mine, tt, target in zip(out["recs"][MIX], out["tt"], out["prep"]["targets"]):
        total += len(target & set(mine[:10]))
        late += len((target & set(mine[:10])) - set(tt[:FIRST]))
    assert a[("count", MIX, "all", "correct_in_top10")] == total > 0
    assert a[("count", MIX, "all", "correct_in_top10_not_in_two_tower_first_3")] == late > 0
    assert f"all: {late:,} of {total:,}" in text

    seeds = pd.read_csv(world.root / "reports/v2/text_vectors_seeds.csv")
    runs = ["cooc_4", "text_4", "mix_4"]
    assert seeds["seed"].tolist() == [*map(str, SEEDS), "average", "std"]
    assert list(seeds.columns) == ["seed", *(f"{g}_{r}" for g in ("overall", "cold") for r in runs)]
    each = seeds.iloc[:3].drop(columns="seed")
    assert np.allclose(seeds.iloc[3, 1:].astype(float), each.mean(), equal_nan=True)
    assert np.allclose(seeds.iloc[4, 1:].astype(float), each.std(ddof=1), equal_nan=True)
    for j, s in enumerate(SEEDS):
        r = cl.quiet_evaluate(out["scored"][("mix_4", s)], out["prep"], world.cfg)
        assert np.isclose(each.iloc[j]["overall_mix_4"], cc.ndcg(r, "all", 10))

    choice = json.loads((world.root / STEP / "text_vectors_choice.json").read_text())
    assert choice == out["choice"] and choice["git_commit"] and choice["why"]
    assert choice["pick"] in {OLD, TEXT, MIX}
    assert choice["settings"]["step3b"] == {"text_share": 0.25}
    assert choice["people_with_another_list_in_safety_check"] == 0
    assert choice["features"] == {OLD: list(cc.ALL_COLS), TEXT: list(tv.TEXT_COLS),
                                  MIX: list(tv.TEXT_COLS)}
    for run, name in (("text_4", TEXT), ("mix_4", MIX)):
        trees, shares = 0, []
        for s in SEEDS:
            model = XGBRanker()
            model.load_model(world.root / STEP / f"ranker_{run}_seed{s}.json")
            assert model.get_booster().feature_names == [*cc.ALL_COLS, *EMBED_COLS]
            trees += model.best_iteration + 1
            shares.append(feature_importance(model, tv.TEXT_COLS).set_index("feature")["share"])
        assert choice["trees"][name] == trees
        for f in tv.TEXT_COLS:
            assert choice["feature_importance"][name][f] == pytest.approx(
                np.mean([x[f] for x in shares]))
        with np.load(world.root / STEP / f"top100_{name}.npz") as z:
            assert z["user_ids"].tolist() == out["prep"]["user_ids"]
            assert np.array_equal(z["recs"], out["recs"][name][:, :100])
            lists = out["tt"][:, :N] if name == TEXT else out["mixed"]
            for mine, cands in zip(z["recs"], lists):              # same candidates, other order
                assert set(mine[mine >= 0]) == set(cands)

    assert "Exactly the same list for all" in text and "Information only, not part of the rule" in text
    summary = text[text.index("=== Summary in plain words"):]
    assert "earlier steps used the same people" in summary and "check group has to confirm" in summary
    assert "test window" not in text and "T2" not in text


def test_saved_mixed_lists_and_the_list_table(world):
    out = world()
    data = load_data(world)
    index = data["common"]["item_index"]
    lists = out["lists"].set_index(["window", "list"])
    assert lists["user_group"].to_dict() == {("T0", "two_tower"): "all", ("T0", "mixed"): "all",
                                             ("T1", "two_tower"): "choose", ("T1", "mixed"): "choose"}
    for w in ("T0", "T1"):
        t = pd.read_parquet(world.root / STEP / f"candidates_mix_{w}.parquet")
        old = pd.read_parquet(world.v2 / "step1b" / "candidates_T0.parquet") if w == "T0" else \
            pd.concat(map(pd.read_parquet, sorted((world.v2 / "step1b/candidates_T1").glob("*"))))
        assert list(t.columns) == list(old.columns)
        assert t["rank"].tolist() == [1, 2, 3, 4] * t["user_id"].nunique()
        assert not t.duplicated(["user_id", "item_id"]).any()
        seen = split.seen_items(data["inter"], toy.CUT[w])
        assert not any(i in seen[u] for u, i in zip(t["user_id"], t["item_id"]))
        tower, _, knn = models(world, data, w)
        users = list(t["user_id"].unique())
        recs = t["item_id"].map(index).to_numpy().reshape(-1, N)
        for col, model in (("tt_score", tower), ("content_cos", knn)):
            assert np.allclose(t[col], model.score_items(users, recs).ravel(), atol=1e-6)
        two_tower = tower.recommend(users, 8, seen)
        assert np.array_equal(recs[:, :FIRST], two_tower[:, :FIRST])
        assert (recs[:, FIRST] != two_tower[:, FIRST]).any()       # really another product

        # correct products, counted by hand
        name = "ranker_A" if w == "T0" else "validation"
        C, lo, hi = split.eval_windows(toy.CUT)[name]
        tg, _ = split.eval_targets(data["inter"], data["items"], C, lo, hi, 5)
        if w == "T1":
            tg = tg[tg["user_id"].isin(out["prep"]["user_ids"])]
        hit = t.merge(tg, on=["user_id", "item_id"])
        row = lists.loc[(w, "mixed")]
        assert row["people"] == tg["user_id"].nunique()
        assert row["people_with_correct"] == hit["user_id"].nunique() > 0
        assert row["correct_all"] == len(hit)
        for g in ("cold", "longtail"):
            assert row[f"correct_{g}"] == (hit["slice"] == g).sum()
        if w == "T0":                                              # only people who teach something
            assert set(users) == set(hit["user_id"])
        else:
            assert users == out["prep"]["user_ids"] and np.array_equal(recs, out["mixed"])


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


# ---------------------------------------------------------------------- as-of rule and training people
@pytest.mark.parametrize("w", ["T0", "T1"])
def test_later_events_change_no_clue_and_no_mixed_list(world, w):
    data, cut = load_data(world), toy.CUT[w]
    inter = pd.read_parquet("interim/interactions.parquet")
    users = sorted(set(inter.loc[(inter["ts"] < cut) & (inter["label"] == 1), "user_id"]))
    changed = inter.copy()
    late = changed["ts"] >= cut
    changed.loc[late, "item_id"] = "i01"
    changed.loc[late, "label"] = 1
    changed = pd.concat([changed, pd.DataFrame({"user_id": users, "item_id": "i02", "ts": cut,
                                                "label": 1})], ignore_index=True)
    results = []
    for ev in (inter, changed):
        d = dict(data, inter=ev)
        tower, clues, knn = models(world, d, w)
        prep = {"user_ids": users, "seen": split.seen_items(ev, cut)}
        mixed = tv.make_mix(prep, tower.recommend(users, 8, prep["seen"]), tower, clues, world.cfg)
        table = tv.candidate_table(tower, knn, users, mixed, tv.item_ids_of(
            data["common"]["item_index"]))
        results.append((mixed, table, clues.features(table["user_id"], table["item_id"])))
    (a, b, c), (x, y, z) = results
    assert late.any() and np.array_equal(a, x) and (a >= 0).all()
    pd.testing.assert_frame_equal(b, y, check_exact=True)
    pd.testing.assert_frame_equal(c, z, check_exact=True)
    assert c.notna().any().all()


def test_a_person_whose_only_correct_product_is_a_text_pick_is_trained_on(world, capsys):
    data = load_data(world)
    inter, common = data["inter"], data["common"]
    ids = tv.item_ids_of(common["item_index"])
    prep = tv.rp.prepare_window(inter, data["items"], common["item_index"], common["cutoffs"],
                                "ranker_A", world.cfg, cut_name="T0")
    tower, clues, knn = models(world, data, "T0")
    tt = tower.recommend(prep["user_ids"], 8, prep["seen"])
    mixed = tv.make_mix(prep, tt, tower, clues, world.cfg)
    # everyone now likes exactly one product in [T0, T1): their text pick
    label_time = (inter["ts"] >= toy.CUT["T0"]) & (inter["ts"] < toy.CUT["T1"])
    data["inter"] = pd.concat([inter[~label_time], pd.DataFrame({
        "user_id": prep["user_ids"], "item_id": ids[mixed[:, FIRST]], "ts": 150, "label": 1})],
        ignore_index=True)
    prep = tv.rp.prepare_window(data["inter"], data["items"], common["item_index"],
                                common["cutoffs"], "ranker_A", world.cfg, cut_name="T0")
    only_text = [u for u, row, t in zip(prep["user_ids"], tt, prep["targets"])
                 if not t & set(row[:N].tolist())]
    assert only_text                                               # the Two-Tower list misses it
    cands = tv.t0_mix_table(prep, mixed, tower, knn, ids)
    table = cl.t0_table(data, cands, N, world.cfg)
    right = table[table["y"] == 1].set_index("user_id")["item_id"]
    assert set(only_text) <= set(right.index)
    for u, pick in zip(prep["user_ids"], ids[mixed[:, FIRST]]):
        assert right[u] == pick


# ---------------------------------------------------------------------- mixed lists
class Tower:
    """Stands in for the Two-Tower: a fixed table of scores."""

    def __init__(self, scores):
        self.scores = scores

    def score_items(self, users, recs):
        s = np.take_along_axis(self.scores, np.clip(recs, 0, None), axis=1)
        return np.where(recs >= 0, s, np.nan).astype(np.float32)


@pytest.fixture
def big():
    """6 people, 400 products, lists of 200 from both models."""
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(6, 400)).astype(np.float32)
    text = np.array([rng.permutation(400)[:200] for _ in range(6)])
    return scores, np.argsort(-scores, axis=1)[:, :200], text


def test_mixed_lists_of_100(big):
    scores, tt, text = big
    mixed = tv.mixed_lists(tt, text, Tower(scores), list("abcdef"), 100, 0.25)
    assert mixed.shape == (6, 100)
    for row, t, x, s in zip(mixed, tt, text, scores):
        assert len(set(row)) == 100
        assert row[:75].tolist() == t[:75].tolist()
        picks = [i for i in x if i not in set(t[:75])][:25]
        assert row[75:].tolist() == sorted(picks, key=lambda i: -s[i])
        assert row.tolist() == sorted(row, key=lambda i: -s[i])    # rank = place by tt_score


def test_rounding_never_moves_the_first_75(big):
    scores, tt, text = big
    noisy = Tower(scores + np.random.default_rng(1).normal(size=scores.shape) * 0.05)
    mixed = tv.mixed_lists(tt, text, noisy, list("abcdef"), 100, 0.25)
    assert np.array_equal(mixed[:, :75], tt[:, :75])


def test_ties_two_tower_first_then_the_text_order(big):
    scores, tt, text = big
    text[:, 10:] = -1                                              # too few text picks
    flat = Tower(np.zeros_like(scores))
    mixed = tv.mixed_lists(tt, text, flat, list("abcdef"), 100, 0.25)
    for row, t, x in zip(mixed, tt, text):
        picks = [i for i in x[:10] if i not in set(t[:75])]
        more = [i for i in t[75:] if i not in picks][:25 - len(picks)]
        assert row.tolist() == [*t[:75], *more, *picks]


@pytest.mark.parametrize("left", [0, 7])
def test_too_few_text_picks_still_give_a_full_list(big, left):
    scores, tt, text = big
    text[2, left:] = -1
    mixed = tv.mixed_lists(tt, text, Tower(scores), list("abcdef"), 100, 0.25)
    assert (mixed >= 0).all() and all(len(set(r)) == 100 for r in mixed)
    row, s = mixed[2], scores[2]
    assert set(text[2, :left]) <= set(row) and row.tolist() == sorted(row, key=lambda i: -s[i])


def test_an_empty_person_stays_empty(big):
    scores, tt, text = big
    tt[1] = text[1] = -1
    mixed = tv.mixed_lists(tt, text, Tower(scores), list("abcdef"), 100, 0.25)
    assert (mixed[1] == -1).all() and (np.delete(mixed, 1, axis=0) >= 0).all()


def test_candidate_table_is_the_table_of_export_candidates(world, tmp_path):
    data = load_data(world)
    tower, _, knn = models(world, data, "T1")
    ids = tv.item_ids_of(data["common"]["item_index"])
    seen = split.seen_items(data["inter"], toy.CUT["T1"])
    users = sorted(seen.index)
    recs = tower.recommend(users, 6, seen)
    recs[0, 4:] = -1
    old = tv.tw.export_candidates(tower, knn, users, seen, 6, tmp_path / "x.parquet", ids, recs)
    pd.testing.assert_frame_equal(tv.candidate_table(tower, knn, users, recs, ids), old,
                                  check_exact=True)


def test_new_columns_come_after_the_16_old_ones():
    old = pd.DataFrame(0.5, index=range(3), columns=["user_id", "item_id", *cc.ALL_COLS, "y"])

    class Clues:
        def features(self, user_ids, item_ids):
            return pd.DataFrame({"embed_cos": [1.0, 2, 3], "embed_last_cos": [4.0, 5, 6]})
    new = tv.add_text_clues(old.copy(), Clues())
    assert list(new.columns) == ["user_id", "item_id", *tv.TEXT_COLS, "y"]
    assert tv.TEXT_COLS == (*FEATURE_COLS, *cc.COOC_COLS, *EMBED_COLS)
    pd.testing.assert_frame_equal(new[old.columns], old)
    assert new["embed_last_cos"].tolist() == [4, 5, 6]


def test_signal_table():
    t = pd.DataFrame({"y": [1, 1, 0, 0], "embed_cos": [0.5, np.nan, 0.1, 0.3],
                      "embed_last_cos": [0.2, 0.4, np.nan, np.nan]})
    s = tv.signal_table({"a": t, "b": t})
    assert s["training table"].tolist() == ["a", "a", "b", "b"] and s["rows"].tolist() == [2] * 4
    assert np.allclose(s["mean_embed_cos"][:2], [0.5, 0.2])
    assert np.allclose(s["mean_embed_last_cos"][:2], [0.3, np.nan], equal_nan=True)


# ---------------------------------------------------------------------- stops
def stops(world, capsys, message, before_a=False):
    before = files(world.root)
    with pytest.raises(SystemExit, match=message):
        world()
    assert files(world.root) == before and not (world.root / STEP).exists()
    text = capsys.readouterr().out
    assert "=== D." not in text and "Paired difference" not in text
    assert not before_a or "=== A." not in text
    return text


@pytest.mark.parametrize("what", ["missing", "empty", "damaged", "no meta"])
def test_stops_before_loading_without_a_good_t0_tower(world, capsys, what):
    if what == "missing":
        world.tower.unlink()
    elif what == "no meta":
        torch.save({"epoch": 1}, world.tower)
    else:
        world.tower.write_bytes(b"" if what == "empty" else world.tower.read_bytes()[:500])
    stops(world, capsys, "T0 Two-Tower of step 1b.*missing or damaged", before_a=True)


@pytest.mark.parametrize("change", ["epoch", "params"])
def test_stops_before_loading_if_the_t0_tower_has_other_settings(world, capsys, change):
    state = torch.load(world.tower, weights_only=False)
    if change == "epoch":
        state["epoch"] = 0
    else:
        state["meta"]["params"]["lr"] = 0.5
    torch.save(state, world.tower)
    stops(world, capsys, "other settings than configs/final.yaml", before_a=True)


def test_stops_before_loading_without_the_vectors(world, capsys):
    (world.v2 / "step3a" / "text_embeddings.json").unlink()
    stops(world, capsys, "an earlier run was cut off", before_a=True)
    (world.v2 / "step3a" / "text_embeddings.npy").unlink()
    stops(world, capsys, "no saved text vectors.*Run step 3a first", before_a=True)


def test_stops_if_the_vectors_are_damaged(world, capsys):
    path = world.v2 / "step3a" / "text_embeddings.npy"
    np.save(path, np.load(path) * 0.5)
    assert "=== B." not in stops(world, capsys, "damaged or was changed")


def test_stops_if_avg_cooc_does_not_repeat_step_2b(world, capsys):
    change_npz(world.saved, nothing_found)
    text = stops(world, capsys, "avg_cooc_4 ranker does not repeat the step 2b result")
    assert "against the list step 2b saved" in text


@pytest.mark.parametrize("what", ["other ids", "missing", "empty"])
def test_stops_before_training_if_the_step_2b_list_is_wrong(world, capsys, what):
    if what == "other ids":
        change_npz(world.saved, lambda ids, recs: (ids[::-1], recs))
    elif what == "missing":
        world.saved.unlink()
    else:
        world.saved.write_bytes(b"")
    text = stops(world, capsys, "Step 3b needs the files of steps 1b and 2b exactly")
    assert "=== B." not in text


def test_stops_if_the_t0_tower_does_not_repeat_step_1b(world, capsys):
    path = world.v2 / "step1b" / "candidates_T0.parquet"
    t = pd.read_parquet(path)
    ids = t["item_id"].to_numpy(dtype=object).reshape(-1, 8)
    t["item_id"] = ids[:, ::-1].ravel()                            # other products in the first 4
    t.to_parquet(path, index=False)
    assert "=== B." not in stops(world, capsys, "T0 Two-Tower does not repeat the lists")


@pytest.mark.parametrize("n_other, ok", [(0, True), (1, True), (2, False)])
def test_t0_lists_need_99_percent_in_any_order(tmp_path, capsys, n_other, ok):
    rng, path = np.random.default_rng(0), tmp_path / "t0.parquet"
    recs, users = np.array([rng.permutation(50)[:6] for _ in range(120)]), [f"u{j}" for j in range(120)]
    people = range(10, 110)                                        # 100 of the 120 are in the file
    index = {f"i{j}": j for j in range(50)}
    old = recs.copy()
    old[:, :4] = old[:, 3::-1]                                     # the same products, other order
    old[10:10 + n_other, 0] = recs[10:10 + n_other, 5]             # another product
    pd.DataFrame({"user_id": np.repeat([users[j] for j in people], 6),
                  "item_id": [f"i{i}" for j in people for i in old[j]], "rank": [*range(1, 7)] * 100,
                  "tt_score": 0.0, "content_cos": 0.0}).to_parquet(path)
    if ok:
        tv.check_t0_lists(recs, users, path, 4, index)
    else:
        with pytest.raises(SystemExit, match="does not repeat the lists"):
            tv.check_t0_lists(recs, users, path, 4, index)
    assert f"for {100 - n_other} of 100 people" in capsys.readouterr().out


def test_stops_if_the_t1_tower_gives_other_scores(world, capsys):
    path = max((world.v2 / "step1b" / "candidates_T1").glob("*"))
    t = pd.read_parquet(path)
    t.loc[0, "tt_score"] += 0.01
    t.to_parquet(path, index=False)
    stops(world, capsys, "T1 Two-Tower gives other scores")


# ---------------------------------------------------------------------- settings
def real_cfg():
    return load_v2_config(tv.tw.load_final())


def test_the_real_settings():
    cfg = real_cfg()
    assert cfg["v2"]["step3b"] == {"text_share": 0.25}             # fixed in advance
    assert cfg["v2"]["step2b"]["ranker_seeds"] == list(range(101, 111))
    tv.check_settings(cfg)
    assert {k: v for k, v in cfg.items() if k != "v2"} == tv.tw.load_final()


@pytest.mark.parametrize("share", [0, 1, -0.25, 1.5, 0.001, 0.999])
def test_wrong_share(share):
    cfg = real_cfg()
    cfg["v2"]["step3b"]["text_share"] = share
    with pytest.raises(ValueError, match="text_share"):
        tv.check_settings(cfg)


# ---------------------------------------------------------------------- decision rule
O, T, M = tv.averages_of(100)
T_V1, T_O, M_V1, M_O, M_T = (T, V1), (T, O), (M, V1), (M, O), (M, T)
ONLY_T, ONLY_M = {T_V1: UP, T_O: UP}, {M_V1: UP, M_O: UP}
BOTH = {**ONLY_T, **ONLY_M}


def diffs(overall, cold=None, longtail=None, n_users=5000):
    """(run, against) -> CI of the difference; the CIs are SAME unless given."""
    rows = []
    for a, b in tv.pairs_to_compare(100):
        for g, given in (("all", overall), ("cold", cold), ("longtail", longtail), ("warm", None)):
            lo, hi = (given or {}).get((a, b), SAME)
            rows.append((a, b, g, "NDCG@10", n_users, (lo + hi) / 2, lo, hi))
            rows.append((a, b, g, "Recall@100", n_users, 0.5, 0.4, 0.6))       # must be ignored
    return pd.DataFrame(rows, columns=["run", "against", "item_group", "metric", "n_users", "value",
                                       "ci_lo", "ci_hi"])


def test_names():
    assert (O, T, M) == ("avg_cooc_100", "avg_text_100", "avg_mix_100")


@pytest.mark.parametrize("overall, cold, pick", [
    ({}, {}, O),                                                   # none passes
    ({T_V1: DOWN, T_O: DOWN, M_V1: DOWN, M_O: DOWN}, {}, O),
    ({T_V1: UP, M_V1: UP}, {}, O),                                 # better than one of the two only
    ({T_O: UP, M_O: UP}, {}, O),
    ({M_T: UP}, {}, O),                                            # not enough without a pass
    (ONLY_T, {}, T),                                               # only text
    ({**ONLY_T, M_T: UP}, {}, T),                                  # mix did not pass: not compared
    (ONLY_M, {}, M),                                               # only mix
    ({**ONLY_M, M_T: DOWN}, {}, M),                                # text did not pass: not compared
    ({**BOTH, M_T: UP}, {}, M),                                    # both, mix clearly better
    (BOTH, {}, T),                                                 # both, no clear difference
    ({**BOTH, M_T: DOWN}, {}, T),
    ({**BOTH, M_T: (0.0, 0.002)}, {}, T),                          # 0 is not above 0
    ({**BOTH, M_T: NAN}, {}, T),
    ({**BOTH, M_T: UP}, {M_T: DOWN}, M),                           # the rule: overall only here
    ({**BOTH, M_T: UP}, {M_V1: DOWN}, T),                          # a clear cold drop
    ({**BOTH, M_T: UP}, {M_O: DOWN}, T),
    ({**BOTH, M_T: UP}, {T_V1: DOWN}, M),
    (BOTH, {T_O: DOWN}, M),
    (BOTH, {T_O: DOWN, M_V1: DOWN}, O),
    (ONLY_T, {T_V1: (-0.002, 0.0)}, T),                            # 0 in the CI: no clear drop
    ({**ONLY_T, T_V1: (0.0, 0.002)}, {}, O),
    ({**ONLY_M, M_O: (0.0, 0.002)}, {}, O),
    ({**ONLY_T, T_V1: NAN}, {}, O), ({**ONLY_T, T_O: NAN}, {}, O),  # a missing number never passes
    (ONLY_T, {T_V1: NAN}, O), (ONLY_T, {T_O: NAN}, O),
    ({**ONLY_M, M_V1: NAN}, {}, O), (ONLY_M, {M_O: NAN}, O),
    ({**ONLY_T, T_V1: (0.001, np.nan)}, {}, O), (ONLY_M, {M_O: (np.nan, 0.002)}, O),
    ({**BOTH, T_O: NAN}, {}, M), (BOTH, {M_O: NAN}, T),
    ({}, {T_V1: UP, T_O: UP, M_V1: UP, M_O: UP}, O),               # a cold gain alone is not enough
])
def test_decision_rule(overall, cold, pick):
    got, why = tv.pick_text_run(diffs(overall, cold), 100, 10)
    assert got == pick and len(why) == 3
    assert why[0].startswith(f"{T}: ") and why[1].startswith(f"{M}: ")
    assert pick != O or ("PASS" not in why[0] + why[1] and "stays" in why[2])
    assert pick != T or "PASS" in why[0]
    assert pick != M or "PASS" in why[1]


@pytest.mark.parametrize("pair, group, pick", [
    (T_V1, "all", M), (T_O, "cold", M), (M_V1, "cold", T), (M_O, "all", T), (M_T, "all", T)])
def test_an_absent_row_never_passes(pair, group, pick):
    d = diffs({**BOTH, M_T: UP})
    assert tv.pick_text_run(d, 100, 10)[0] == M
    gone = (d["run"] == pair[0]) & (d["against"] == pair[1]) & (d["item_group"] == group)
    assert tv.pick_text_run(d[~gone], 100, 10)[0] == pick


def test_small_group_gains_are_shown_but_never_decide():
    d = diffs({}, {T_O: UP, M_V1: DOWN}, {M_O: UP, M_T: NAN})
    lines = tv.small_group_gains(d, 100, 10)
    assert len(lines) == 2 and "UNSTABLE" not in "".join(lines)
    assert lines[0].startswith(f"{T} is clearly better than {O} for brand-new products")
    assert lines[1].startswith(f"{M} is clearly better than {O} for long-tail products")
    assert tv.pick_text_run(d, 100, 10)[0] == O
    assert tv.small_group_gains(diffs(BOTH), 100, 10) == []
    assert "UNSTABLE: only 900 people" in tv.small_group_gains(diffs({}, {T_O: UP}, None, 900),
                                                               100, 10)[0]


def test_no_test_window_option():
    opts = {o for a in tv.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--interim", "--artifacts", "--reports"}
    assert (tv.WINDOW, tv.CUT) == ("validation", "T1")
