"""Item content features: category ids + TF-IDF(title+features+description) -> 128-d SVD.

Plain-words summary
-------------------
* TF-IDF turns an item's text into a long sparse list of word weights (rare words weigh more).
* Truncated SVD squeezes that long list into 128 dense numbers that keep most of the signal.
* We then scale each vector to length 1 (L2-normalise) so a dot product is a cosine similarity.

Why THREE fits (one per cutoff)
-------------------------------
Each retriever trains only on data before its cutoff, so its text model must not know words or
categories that only appear in items first reviewed later. We therefore refit the vectorizer, the
SVD and the category vocabulary separately for each cutoff C, using only items with
has_meta=True and GLOBAL first_ts < C ("fit items"):
  * T0: ranker's validation retriever (trains before T0)
  * T1: validation retriever and ranker's test retriever (train before T1)
  * T2: final test retriever (train+val, cutoff T2)
Items with first_ts >= C are "cold": never in the fit, but they still get a vector by transform.
Rows are always items sorted by item_id, so row i is the same item in T0, T1 and T2.

Never uses average_rating, rating_number or review text.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

WINDOWS = ("T0", "T1", "T2")
TEXT_COLS = ("title", "features", "description")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def _as_text(v) -> str:
    """None / NaN / empty -> ''; list or array -> items joined by spaces."""
    if v is None:
        return ""
    if isinstance(v, (list, tuple, np.ndarray)):
        return " ".join(str(x) for x in v if x is not None and str(x) != "nan")
    if isinstance(v, float) and np.isnan(v):
        return ""
    return str(v)


def item_text(row) -> str:
    """title + features + description joined with spaces (missing parts are skipped)."""
    parts = (_as_text(row[c]) for c in TEXT_COLS)
    return " ".join(p.strip() for p in parts if p.strip())


def _category_path(v) -> list[str]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    return [str(x) for x in v]


def fit_items_for(items: pd.DataFrame, cutoff: float) -> list:
    """Fit items for cutoff C: has_meta and GLOBAL first_ts < C (never windowed interactions)."""
    m = items["has_meta"].astype(bool) & (items["first_ts"] < cutoff)
    return items.loc[m, "item_id"].tolist()


def _vocab(values) -> dict:
    """Category name -> id. Id 0 is reserved for 'unknown'."""
    return {c: i + 1 for i, c in enumerate(sorted(set(values)))}


def build_item_features(items: pd.DataFrame, fit_item_ids, cfg: dict) -> dict:
    """Fit TF-IDF/SVD/category vocab on `fit_item_ids` only, then transform every has_meta item.

    Returns a dict: content [n,svd_dim] float32, item_ids (sorted), top_cat / leaf_cat (int arrays,
    0 = unknown), cat_vocab {"top":..., "leaf":...}, vectorizer, svd, empty_text (bool mask) and
    stats (n_fit, vocab_size, explained_variance, n_empty_text).
    """
    fc = cfg["features"]
    df = items[items["has_meta"].astype(bool)].sort_values("item_id").reset_index(drop=True)
    fit_mask = df["item_id"].isin(set(fit_item_ids)).to_numpy()
    if not fit_mask.any():
        raise ValueError("No fit items: nothing to fit TF-IDF/SVD on.")

    texts = [item_text(r) for _, r in df.iterrows()]
    empty = np.array([t == "" for t in texts])

    # Category ids: vocabulary from fit items only; anything else -> 0 (unknown).
    paths = [_category_path(v) for v in df["categories"]]
    fit_paths = [p for p, f in zip(paths, fit_mask, strict=True) if f and p]
    top_vocab = _vocab(p[0] for p in fit_paths)
    leaf_vocab = _vocab(p[-1] for p in fit_paths)
    top = np.array([top_vocab.get(p[0], 0) if p else 0 for p in paths], dtype=np.int32)
    leaf = np.array([leaf_vocab.get(p[-1], 0) if p else 0 for p in paths], dtype=np.int32)

    fit_texts = [t for t, f in zip(texts, fit_mask, strict=True) if f and t]
    vec = TfidfVectorizer(max_features=fc["tfidf_max_features"],
                          ngram_range=tuple(fc["tfidf_ngram"]))
    x_fit = vec.fit_transform(fit_texts)
    # SVD needs n_components < number of features/rows; only toy data hits this cap.
    k = max(1, min(fc["svd_dim"], x_fit.shape[1] - 1, x_fit.shape[0] - 1))
    svd = TruncatedSVD(n_components=k, random_state=cfg["seed"])
    svd.fit(x_fit)

    z = svd.transform(vec.transform(texts)).astype(np.float32)
    if k < fc["svd_dim"]:  # keep the width fixed even for tiny toy fits
        z = np.pad(z, ((0, 0), (0, fc["svd_dim"] - k)))
    z = l2_normalize(z).astype(np.float32)
    z[empty] = 0.0

    return {
        "content": z, "item_ids": df["item_id"].tolist(), "top_cat": top, "leaf_cat": leaf,
        "cat_vocab": {"top": top_vocab, "leaf": leaf_vocab}, "vectorizer": vec, "svd": svd,
        "empty_text": empty, "titles": df["title"].map(_as_text).tolist(),
        "first_ts": df["first_ts"].to_numpy(),
        "stats": {"n_fit": int(fit_mask.sum()), "vocab_size": len(vec.vocabulary_),
                  "explained_variance": float(svd.explained_variance_ratio_.sum()),
                  "n_empty_text": int(empty.sum())},
    }


def build_all_windows(items: pd.DataFrame, cutoffs: dict, cfg: dict, out_dir) -> dict:
    """Build and save features for T0, T1, T2 (cutoff values come from `cutoffs`, never hard-coded).

    Writes out_dir/{T0,T1,T2}/{content.npy, categories.npz, cat_vocab.json, vectorizer.joblib,
    svd.joblib} and out_dir/item_index.json. Returns {window: result dict}.
    """
    out = Path(out_dir)
    results, index = {}, None
    for w in WINDOWS:
        C = cutoffs[w]
        res = build_item_features(items, fit_items_for(items, C), cfg)
        res["cutoff"] = C
        if index is None:
            index = {iid: i for i, iid in enumerate(res["item_ids"])}
        assert res["item_ids"] == list(index), "row order must match across windows"
        d = out / w
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "content.npy", res["content"])
        np.savez(d / "categories.npz", top=res["top_cat"], leaf=res["leaf_cat"])
        (d / "cat_vocab.json").write_text(json.dumps(res["cat_vocab"]))
        joblib.dump(res["vectorizer"], d / "vectorizer.joblib")
        joblib.dump(res["svd"], d / "svd.joblib")
        results[w] = res
    (out / "item_index.json").write_text(json.dumps(index))
    return results
