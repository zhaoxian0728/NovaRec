"""Toy-data tests for novarec.data.features (no real files needed)."""
import json

import numpy as np
import pandas as pd

from novarec.data import features as F

CFG = {"seed": 42, "features": {"svd_dim": 4, "tfidf_max_features": 1000, "tfidf_ngram": [1, 2]}}
C = 100


def toy_items():
    rows = [
        ("a1", "red running shoes", "light mesh", "good for road running", ["Sports", "Shoes", "Run"], 10),
        ("a2", "blue running shoes", "soft sole", "road running trainer", ["Sports", "Shoes", "Run"], 20),
        ("a3", "camping tent two person", "waterproof", "easy setup tent", ["Sports", "Camp", "Tents"], 30),
        ("a4", "camping sleeping bag", "warm", "winter sleeping bag", ["Sports", "Camp", "Bags"], 40),
        ("a5", "yoga mat thick", "non slip", "mat for yoga", ["Sports", "Yoga", "Mats"], 50),
        ("a6", "fishing rod carbon", "lightweight", "rod for lake fishing", ["Sports", "Fish", "Rods"], 60),
        ("a7", "cycling helmet", "vents", "safe helmet for cycling", ["Sports", "Bike", "Helmets"], 70),
        ("a8", "hiking boots leather", "grip", "boots for hiking trails", ["Sports", "Shoes", "Hike"], 80),
        # cold at C=100: new word "zeppelin", new category
        ("c1", "zeppelin shoes running", "light", "running shoes", ["Sports", "Air", "Zeppelins"], 150),
        # missing / odd text
        ("e1", None, float("nan"), [], [], 5),
        ("e2", "", "", "", ["Sports", "Shoes", "Run"], 6),
        ("l1", ["list", "title"], ["feat one", "feat two"], ["desc"], ["Sports"], 7),
    ]
    return pd.DataFrame(rows, columns=["item_id", "title", "features", "description",
                                       "categories", "first_ts"]).assign(has_meta=True)


def build(items=None, cutoff=C, cfg=CFG):
    items = toy_items() if items is None else items
    return build_with(items, cutoff, cfg)


def build_with(items, cutoff, cfg):
    return F.build_item_features(items, F.fit_items_for(items, cutoff), cfg)


def test_shape_dtype_and_norms():
    r = build()
    z = r["content"]
    assert z.shape == (12, 4) and z.dtype == np.float32
    norms = np.linalg.norm(z, axis=1)
    assert np.allclose(norms[~r["empty_text"]], 1.0, atol=1e-5)
    assert np.all(z[r["empty_text"]] == 0)
    assert r["stats"]["n_empty_text"] == 2  # e1 (None/NaN) and e2 ("")


def test_cold_item_gets_vector():
    r = build()
    i = r["item_ids"].index("c1")
    assert np.linalg.norm(r["content"][i]) > 0.5


def test_vocabulary_from_fit_items_only():
    r = build()
    assert "zeppelin" not in r["vectorizer"].vocabulary_
    assert "running" in r["vectorizer"].vocabulary_


def test_category_vocab_from_fit_items_only():
    r = build()
    i = r["item_ids"].index("c1")
    assert r["leaf_cat"][i] == 0  # brand-new leaf -> unknown
    assert r["top_cat"][i] > 0    # "Sports" is known
    assert "Zeppelins" not in r["cat_vocab"]["leaf"]
    assert r["leaf_cat"][r["item_ids"].index("a1")] > 0


def test_fit_sets_nested():
    items = toy_items()
    s0, s1, s2 = (set(F.fit_items_for(items, c)) for c in (30, 60, 100))
    assert s0 < s1 < s2
    assert "c1" not in s2


def test_missing_text_does_not_crash():
    r = build()
    for iid in ("e1", "e2"):
        assert not r["content"][r["item_ids"].index(iid)].any()
    assert r["content"][r["item_ids"].index("l1")].any()  # list fields are joined


def test_same_seed_same_matrix():
    assert np.array_equal(build()["content"], build()["content"])


def test_build_all_windows_files_and_row_order(tmp_path):
    cut = {"T0": 30, "T1": 60, "T2": 100}
    res = F.build_all_windows(toy_items(), cut, CFG, tmp_path)
    for w in F.WINDOWS:
        for f in ("content.npy", "categories.npz", "cat_vocab.json",
                  "vectorizer.joblib", "svd.joblib"):
            assert (tmp_path / w / f).exists()
        assert np.load(tmp_path / w / "content.npy").dtype == np.float32
    assert res["T0"]["item_ids"] == res["T2"]["item_ids"] == sorted(res["T0"]["item_ids"])
    index = json.loads((tmp_path / "item_index.json").read_text())
    assert list(index.values()) == list(range(len(index)))
    assert res["T0"]["stats"]["n_fit"] < res["T2"]["stats"]["n_fit"]
