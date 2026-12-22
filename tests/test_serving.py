"""Day 9a: FAISS index, live pipeline and export helpers on a tiny fake serving folder.

The folder is written by scripts/export_serving.py's own serving_arrays + write_bundle, so it
has the real format. Vectors are random; interactions are a small toy world around T2 = 1000
(events after T2 too, a user with many seen items, a cold item, an item without metadata, an
item with empty text, items without categories). No real data, no torch.
"""
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from xgboost import XGBRanker

from novarec.config import ROOT
from novarec.models.content_knn import ContentKNN
from novarec.ranking.features import FEATURE_COLS, build_ranker_table
from novarec.rerank.mmr import mmr_batch
from novarec.serve import index as fidx
from novarec.serve.pipeline import Pipeline, UnknownUserError, score_ranker

SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


es = _load("export_serving")
cs = _load("check_serving")

T2 = 1000.0
CUTOFFS = {"T0": 600.0, "T1": 800.0, "T2": T2, "window_end": 2000.0}
N_ITEMS, D, DIM = 300, 8, 8
NOT_IN_CATALOG = 7          # an item row that is in item_index but not in the catalog
EMPTY_TEXT = 5              # an item with an all-zero content vector
NO_META = "x_nometa"        # an item without metadata (not in item_index)


def _unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def _world(seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"i{j:03d}" for j in range(N_ITEMS)]
    first_ts = rng.uniform(0, 900, N_ITEMS)
    cold = rng.choice(np.arange(10, N_ITEMS), 30, replace=False)
    first_ts[cold] = rng.uniform(T2, 1900, len(cold))
    parents, leaves = ["Camping", "Cycling", "Fishing"], ["Gloves", "Bags", "Shoes", "Lights"]
    cats = []
    for j in range(N_ITEMS):
        if j % 23 == 0:
            cats.append([])                                           # no categories
        elif j % 31 == 0:
            cats.append([parents[j % 3], leaves[j % 4]])              # path without the root
        else:
            cats.append(["Sports & Outdoors", parents[j % 3], leaves[(j // 3) % 4]])
    items = pd.DataFrame({"item_id": ids + [NO_META], "title": [f"Item {i}" for i in ids] + [None],
                          "categories": cats + [[]], "first_ts": list(first_ts) + [100.0],
                          "has_meta": [True] * N_ITEMS + [False]})
    item_index = {i: j for j, i in enumerate(ids)}
    content = _unit(rng.normal(size=(N_ITEMS, D)))
    content[EMPTY_TEXT] = 0.0

    rows = []
    for u in range(30):
        for _ in range(rng.integers(4, 15)):
            rows.append((f"u{u:02d}", ids[rng.integers(N_ITEMS)], float(rng.uniform(0, 1500)),
                         int(rng.random() < 0.6)))
    rows += [("u00", "i011", 200.0, 1), ("u00", "i011", 300.0, 1),      # repeated positive
             ("u01", ids[3], 100.0, 1), ("u01", NO_META, 900.0, 1),     # last like has no meta
             ("u02", "i020", 500.0, 1), ("u02", "i021", 950.0, 1), ("u02", "i022", 950.0, 1),
             ("u03", ids[EMPTY_TEXT], 990.0, 1),                        # last like: empty text
             ("nohist", NO_META, 100.0, 1)]                             # no usable positive
    # heavy: 150 seen items before T2, most of them low ratings.
    for j, i in enumerate(rng.choice(N_ITEMS, 150, replace=False)):
        rows.append(("heavy", ids[i], float(rng.uniform(0, 990)), int(j < 5)))
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "label"])
    return items, item_index, content, inter, set(cold.tolist())


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    rng = np.random.default_rng(1)
    items, item_index, content, inter, cold = _world()
    catalog_idx = np.array([j for j in range(N_ITEMS) if j != NOT_IN_CATALOG])

    # cold_fan: has seen every catalog item but 40 (one cold item among them) -> 40 candidates.
    cold_item = min(cold)
    keep = {cold_item} | set([r for r in catalog_idx.tolist() if r != cold_item][:39])
    fan_seen = [r for r in catalog_idx.tolist() if r not in keep]
    fan = [("cold_fan", f"i{r:03d}", 500.0, int(r == fan_seen[-1])) for r in fan_seen]
    inter = pd.concat([inter, pd.DataFrame(fan, columns=inter.columns)], ignore_index=True)
    knn = ContentKNN().fit(inter, items, cutoffs=CUTOFFS, window="T2", item_index=item_index,
                           content=content)

    hist = inter[(inter["label"] == 1) & (inter["ts"] < T2) & inter["item_id"].isin(item_index)]
    user_ids = sorted(hist["user_id"].unique())
    item_vecs = _unit(rng.normal(size=(N_ITEMS, DIM)))
    user_vecs = _unit(rng.normal(size=(len(user_ids), DIM)))
    user_vecs[user_ids.index("cold_fan")] = item_vecs[cold_item]     # cold item = best match
    leaf_rules = rng.integers(0, 5, N_ITEMS)
    arrays = es.serving_arrays(inter, items, item_index, content, leaf_rules, T2, catalog_idx,
                               knn, user_ids, user_vecs, item_vecs)

    # A ranker that stopped early: best iteration < number of saved trees - 1.
    X = pd.DataFrame(rng.normal(size=(600, len(FEATURE_COLS))).astype(np.float32),
                     columns=list(FEATURE_COLS))
    Xv = pd.DataFrame(rng.normal(size=(200, len(FEATURE_COLS))).astype(np.float32),
                      columns=list(FEATURE_COLS))
    ranker = XGBRanker(objective="rank:ndcg", eval_metric="ndcg@10", n_estimators=200,
                       learning_rate=0.3, early_stopping_rounds=3, random_state=0)
    ranker.fit(X, rng.integers(0, 2, 600), qid=np.repeat(np.arange(60), 10),
               eval_set=[(Xv, rng.integers(0, 2, 200))], eval_qid=[np.repeat(np.arange(20), 10)],
               verbose=False)
    d = tmp_path_factory.mktemp("serving_src")
    ranker.save_model(d / "ranker.json")
    (d / "ranker.json.meta.json").write_text(json.dumps(
        {"info": {"best_iteration": int(ranker.best_iteration)}}))
    meta = es.ranker_meta_from(d / "ranker.json", d / "ranker.json.meta.json")
    settings = {"T2": T2, "k_retrieval": 100, "k_rank": 10, "mmr_lambda": 0.85,
                "use_rules": False, "category_cap": 3, "cold_floor": True,
                "versions": {"xgboost": xgb.__version__}}
    out = tmp_path_factory.mktemp("bundle") / "serving"
    item_ids = es.item_ids_of(item_index)
    es.write_bundle(out, arrays, es.items_meta_table(items, item_ids), d / "ranker.json", meta,
                    settings, {"seed": 0, "k": 10, "users": [], "top10": []})
    pipe = Pipeline(out)
    seen = inter[inter["ts"] < T2].groupby("user_id")["item_id"].agg(set).to_dict()
    return {"pipe": pipe, "out": out, "inter": inter, "items": items, "item_index": item_index,
            "content": content, "knn": knn, "user_ids": user_ids, "ranker": ranker,
            "seen": seen, "cold_item": cold_item, "item_ids": item_ids}


# ---------------------------------------------------------------------- FAISS
def test_faiss_equals_brute_force(tmp_path):
    rng = np.random.default_rng(0)
    vecs, q = rng.normal(size=(500, 16)).astype(np.float32), rng.normal(size=16).astype(np.float32)
    idx = fidx.build_index(vecs)
    scores, rows = fidx.search(idx, q, 20)
    brute = vecs @ q
    assert rows.tolist() == np.argsort(-brute)[:20].tolist()
    np.testing.assert_allclose(scores, brute[rows], rtol=1e-5, atol=1e-5)
    fidx.save(idx, tmp_path / "i.faiss")
    s2, r2 = fidx.search(fidx.load(tmp_path / "i.faiss"), q, 20)
    assert r2.tolist() == rows.tolist() and np.array_equal(s2, scores)
    assert len(fidx.search(idx, q, 10_000)[1]) == 500                 # never padded with -1


# ---------------------------------------------------------------------- requests
def test_seen_never_shown_no_duplicates_k_respected(toy):
    p, ids = toy["pipe"], toy["item_ids"]
    for u in toy["user_ids"]:
        for k in (1, 10, 50):
            got = [it["item_id"] for it in p.recommend(u, k=k)["items"]]
            n_cand = len(p.retrieve(p.user_index(u))[0])
            assert len(got) == min(k, n_cand)
            assert len(set(got)) == len(got)
            assert not set(got) & toy["seen"].get(u, set())
            assert ids[NOT_IN_CATALOG] not in got


def test_bad_k_and_unknown_user(toy):
    p = toy["pipe"]
    u = toy["user_ids"][0]
    for k in (0, 51, 2.5, True, "10"):
        with pytest.raises(ValueError, match="1 to 50"):
            p.recommend(u, k=k)
    for who in ("nohist", "nobody"):
        with pytest.raises(UnknownUserError, match="out of scope"):
            p.recommend(who)
    assert issubclass(UnknownUserError, KeyError)


def test_many_seen_items_still_100_candidates(toy):
    p = toy["pipe"]
    seen = toy["seen"]["heavy"]
    assert len(seen) >= 150
    items, tt, rank = p.retrieve(p.user_index("heavy"))
    assert len(items) == 100 and len(set(items.tolist())) == 100
    assert not {toy["item_ids"][i] for i in items} & seen
    assert rank.tolist() == list(range(1, 101)) and np.all(np.diff(tt) <= 1e-6)


def test_cold_item_can_be_recommended(toy):
    p, c = toy["pipe"], toy["cold_item"]
    assert p.is_cold[c]
    items, _, _ = p.retrieve(p.user_index("cold_fan"))
    assert items[0] == c and len(items) == 40
    res = p.recommend("cold_fan", k=50)["items"]
    hit = [it for it in res if it["item_id"] == toy["item_ids"][c]]
    assert hit and hit[0]["is_cold"] is True


def test_result_fields_and_timings(toy):
    res = toy["pipe"].recommend(toy["user_ids"][0], k=5)
    assert set(res["timings_ms"]) == {"retrieval", "rank", "rerank", "total"}
    assert all(v >= 0 for v in res["timings_ms"].values())
    assert set(res["items"][0]) == {"item_id", "title", "category", "is_cold", "tt_score",
                                    "ranker_score"}


# ---------------------------------------------------------------------- correctness
def test_live_features_equal_build_ranker_table(toy):
    p = toy["pipe"]
    live, parts = [], []
    for u in toy["user_ids"]:
        r = p.user_index(u)
        items, tt, rank = p.retrieve(r)
        cc = p.content_cos(r, items)
        live.append(p.features(r, items, tt, rank, cc))
        parts.append(pd.DataFrame({"user_id": u, "item_id": toy["item_ids"][items], "rank": rank,
                                   "tt_score": tt, "content_cos": cc}))
        ref_cc = toy["knn"].score_items([u], items[None, :])[0]
        np.testing.assert_allclose(cc, ref_cc, atol=1e-5, equal_nan=True)
        np.testing.assert_allclose(tt, p.user_vecs[r] @ p.item_vecs[items].T, atol=1e-5)
    live = np.vstack(live)
    cands = pd.concat(parts, ignore_index=True)
    ref = build_ranker_table(cands, toy["inter"], toy["items"], as_of=T2,
                             content=toy["content"], item_index=toy["item_index"])
    res = es.compare_features(live, ref[list(FEATURE_COLS)].to_numpy(np.float32))
    assert all(r["ok"] for r in res), [r for r in res if not r["ok"]]
    for c in ("item_age_days", "cat_id", "cat_share", "last_item_cos"):   # NaN is really tested
        assert ref[c].isna().any() and ref[c].notna().any(), c


def test_best_iteration_is_used(toy):
    p, ranker = toy["pipe"], toy["ranker"]
    assert ranker.best_iteration < p.booster.num_boosted_rounds() - 1     # stopped early
    r = p.user_index(toy["user_ids"][0])
    items, tt, rank = p.retrieve(r)
    X = p.features(r, items, tt, rank, p.content_cos(r, items))
    want = ranker.predict(pd.DataFrame(X, columns=list(FEATURE_COLS)))
    np.testing.assert_allclose(p.rank(X), want, rtol=0, atol=1e-6)
    np.testing.assert_allclose(score_ranker(p.booster, X, ranker.best_iteration), want, atol=1e-6)
    all_trees = p.booster.predict(xgb.DMatrix(X, feature_names=list(FEATURE_COLS)))
    assert not np.allclose(all_trees, want, atol=1e-6)                   # the trap is real


def test_rerank_is_mmr_batch_on_ranker_order(toy):
    p = toy["pipe"]
    for u in toy["user_ids"][:10]:
        r = p.user_index(u)
        items, tt, rank = p.retrieve(r)
        s = p.rank(p.features(r, items, tt, rank, p.content_cos(r, items)))
        order = np.lexsort((rank, -s.astype(np.float64)))
        top = mmr_batch(s[order][None], items[order][None], p.content, k=10, lam=0.85)[0]
        want = [toy["item_ids"][i] for i in items[order][top[top >= 0]]]
        assert [it["item_id"] for it in p.recommend(u, k=10)["items"]] == want


def test_serving_does_not_import_torch():
    code = ("import sys, novarec.serve.index, novarec.serve.pipeline, novarec.serve.api; "
            "bad = [m for m in sys.modules if m == 'torch' or m.startswith('torch.')]; "
            "assert not bad, bad")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       check=False)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------------- export / check scripts
def test_export_refuses_missing_or_empty_input(tmp_path):
    good = tmp_path / "good.parquet"
    good.write_bytes(b"x")
    es.check_inputs({"good": good})
    empty = tmp_path / "empty.parquet"
    empty.write_bytes(b"")
    with pytest.raises(SystemExit, match="0 bytes"):
        es.check_inputs({"good": good, "empty": empty})
    with pytest.raises(SystemExit, match="missing"):
        es.check_inputs({"gone": tmp_path / "gone.npy"})


def test_catalog_size_check():
    es.check_catalog_size(300_656)
    es.check_catalog_size(123, expect=None)                              # switched off (toy)
    with pytest.raises(SystemExit, match="300,656"):
        es.check_catalog_size(296_807)


def test_check_serving_pass_and_fail(toy, capsys):
    p, out = toy["pipe"], toy["out"]
    users = toy["user_ids"][:6]
    top = [[it["item_id"] for it in p.recommend(u, 10)["items"]] for u in users]
    (out / "parity.json").write_text(json.dumps({"seed": 0, "k": 10, "users": users,
                                                 "top10": top}))
    assert cs.run_check(out)["n_match"] == 6
    bad = [t[::-1] for t in top[:3]] + top[3:]
    (out / "parity.json").write_text(json.dumps({"seed": 0, "k": 10, "users": users,
                                                 "top10": bad}))
    r = cs.run_check(out, max_diff=2)
    assert not r["ok"] and r["n_match"] == 3 and r["diffs"][0]["first_slot"] == 1
    with pytest.raises(SystemExit, match="does not reproduce"):
        cs.main(str(out))
    assert "frozen:" in capsys.readouterr().out
