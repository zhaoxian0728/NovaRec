"""Day 9. Three-stage pipeline for ONE request: retrieve (FAISS) -> rank (XGBoost) -> re-rank (MMR).

It serves the final system of the Day 8 test (stage C) as of T2, from the files that
scripts/serving/export_serving.py wrote to artifacts/serving/. Everything is loaded once in
Pipeline(serving_dir); a request then uses numpy lookups only (no pandas, no torch).

Plain words
-----------
* user row / item row = position of a user / item in the exported arrays. Item rows follow
  item_index.json, so item row i is the same item everywhere (vectors, content, features).
* catalog = the items the Two-Tower may recommend (the eligible test catalog, cold items included).
  Only these are in the FAISS index.
* seen = items the user touched before T2 (any rating). They are never recommended.
* CSR = one long array holding every user's list back to back, plus `ptr`: user r's part is
  values[ptr[r]:ptr[r+1]]. It stores lists of different lengths compactly.
* best iteration: the ranker stopped early. Only trees 0..best are used; a plain xgboost Booster
  would use every saved tree unless told otherwise, which gives different scores.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from novarec.ranking.features import FEATURE_COLS
from novarec.rerank.mmr import apply_rules, full_order, mmr_batch

from .index import build_index, search

K_MIN, K_MAX = 1, 50
ITEM_COLS = ("item_log_pos", "item_pos_30d", "item_age_days", "is_cold", "cat_id")
USER_COLS = ("user_hist_len", "user_days_since_last", "user_mean_log_pop")
ARRAYS = (   # artifacts/serving/<name>.npy
    "item_vecs", "catalog_idx", "user_ids", "user_vecs", "content", "item_feats", "leaf_path",
    "leaf_rules", "is_cold", "user_feats", "seen_ptr", "seen_items", "knn_ptr", "knn_items",
    "catshare_ptr", "catshare_leaf", "catshare_count", "last_item",
)
JSONS = ("settings.json", "ranker_meta.json", "parity.json")
OTHER = ("ranker.json", "items_meta.parquet")


class UnknownUserError(KeyError):
    """The user has no usable positive before T2, so there is no user vector."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "unknown user"


class UnknownItemError(KeyError):
    """The item id is not in the exported item list (items_meta.parquet)."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "unknown item"


def bundle_files() -> list[str]:
    return [f"{a}.npy" for a in ARRAYS] + list(JSONS) + list(OTHER)


def score_ranker(booster: xgb.Booster, X: np.ndarray, best_iteration: int) -> np.ndarray:
    """Ranker scores using trees 0..best_iteration only (same as XGBRanker.predict)."""
    dm = xgb.DMatrix(np.asarray(X, dtype=np.float32), feature_names=list(FEATURE_COLS),
                     missing=np.nan)
    return booster.predict(dm, iteration_range=(0, int(best_iteration) + 1)).astype(np.float32)


def _unit_rows(x: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1 exactly as ContentKNN does it."""
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


class Pipeline:
    def __init__(self, serving_dir="artifacts/serving"):
        d = Path(serving_dir)
        missing = [f for f in bundle_files() if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f"{d} is missing {missing}. Unzip serving_bundle.zip into "
                                    f"artifacts/ so that artifacts/serving/settings.json exists.")
        self.dir = d
        self.settings = json.loads((d / "settings.json").read_text())
        self.ranker_meta = json.loads((d / "ranker_meta.json").read_text())
        if list(self.ranker_meta["feature_cols"]) != list(FEATURE_COLS):
            raise ValueError(f"ranker feature order {self.ranker_meta['feature_cols']} differs "
                             f"from FEATURE_COLS {list(FEATURE_COLS)}.")
        a = {n: np.load(d / f"{n}.npy") for n in ARRAYS}
        self.item_vecs = a["item_vecs"].astype(np.float32)
        self.catalog_idx = a["catalog_idx"].astype(np.int64)
        self.user_vecs = a["user_vecs"].astype(np.float32)
        self.content = a["content"].astype(np.float32)
        self.item_feats, self.user_feats = a["item_feats"], a["user_feats"]
        self.leaf_path = a["leaf_path"].astype(np.int64)
        self.leaf_rules = a["leaf_rules"].astype(np.int64)
        self.is_cold = a["is_cold"].astype(bool)
        self.seen_ptr, self.seen_items = a["seen_ptr"], a["seen_items"].astype(np.int64)
        self.knn_ptr, self.knn_items = a["knn_ptr"], a["knn_items"].astype(np.int64)
        self.cs_ptr, self.cs_leaf = a["catshare_ptr"], a["catshare_leaf"].astype(np.int64)
        self.cs_count = a["catshare_count"].astype(np.float64)
        self.last_item = a["last_item"].astype(np.int64)
        self.has_text = np.einsum("ij,ij->i", self.content, self.content) > 0
        self.user_row = {u: r for r, u in enumerate(a["user_ids"].tolist())}

        meta = pq.read_table(d / "items_meta.parquet").to_pydict()
        self.item_ids = np.array(meta["item_id"], dtype=object)
        self.titles = np.array(meta["title"], dtype=object)
        self.leaf_names = np.array(meta["leaf_name"], dtype=object)
        n_items = len(self.item_ids)
        self.item_row = {str(i): r for r, i in enumerate(self.item_ids.tolist())}
        self.parity_users = [str(u) for u in
                             json.loads((d / "parity.json").read_text()).get("users", [])]
        for name, arr in (("item_vecs", self.item_vecs), ("content", self.content),
                          ("item_feats", self.item_feats), ("is_cold", self.is_cold)):
            if len(arr) != n_items:
                raise ValueError(f"{name} has {len(arr)} rows, items_meta has {n_items}.")

        self.index = build_index(self.item_vecs[self.catalog_idx])
        self.booster = xgb.Booster(model_file=str(d / "ranker.json"))
        self.best_iteration = int(self.ranker_meta["best_iteration"])
        attr = self.booster.attr("best_iteration")
        if attr is not None and int(attr) != self.best_iteration:
            raise ValueError(f"ranker.json says best iteration {attr}, ranker_meta.json says "
                             f"{self.best_iteration}.")
        if self.booster.num_boosted_rounds() <= self.best_iteration:
            raise ValueError("ranker.json has fewer trees than its best iteration.")

        s = self.settings
        self.k_ret, self.lam = int(s["k_retrieval"]), float(s["mmr_lambda"])
        self.use_rules, self.cap = bool(s["use_rules"]), int(s["category_cap"])
        self.cold_floor = bool(s["cold_floor"])

    # ------------------------------------------------------------------ stages
    def user_index(self, user_id) -> int:
        r = self.user_row.get(user_id)
        if r is None:
            raise UnknownUserError(
                f"unknown user {user_id!r}: no usable positive before T2, so there is no user "
                f"vector (user cold-start is out of scope).")
        return r

    def item_index(self, item_id) -> int:
        r = self.item_row.get(str(item_id))
        if r is None:
            raise UnknownItemError(f"unknown item {item_id!r}: it is not in the serving item list.")
        return r

    def history(self, user_id, limit: int = 10) -> tuple[np.ndarray, int]:
        """(first `limit` liked item rows before T2, total count). ContentKNN order, NOT time order."""
        r = self.user_index(user_id)
        h = self.knn_items[self.knn_ptr[r]:self.knn_ptr[r + 1]]
        return h[:int(limit)], len(h)

    def similar(self, item_id, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Catalog items whose item-tower vector has the largest dot product with this item's
        vector, best first, the item itself left out: (item rows, scores)."""
        row = self.item_index(item_id)
        scores, rows = search(self.index, self.item_vecs[row], int(k) + 1)
        items = self.catalog_idx[rows]
        keep = items != row
        return items[keep][:int(k)], scores[keep][:int(k)]

    def retrieve(self, urow: int):
        """Two-Tower top k_retrieval unseen catalog items: (item rows, tt_score, rank 1..m)."""
        seen = self.seen_items[self.seen_ptr[urow]:self.seen_ptr[urow + 1]]
        u = self.user_vecs[urow]
        _, rows = search(self.index, u, self.k_ret + len(seen))   # room for every seen item
        items = self.catalog_idx[rows]
        items = items[~np.isin(items, seen)][:self.k_ret]
        tt = (self.item_vecs[items] * u).sum(axis=-1).astype(np.float32)
        return items, tt, np.arange(1, len(items) + 1, dtype=np.float32)

    def content_cos(self, urow: int, items: np.ndarray) -> np.ndarray:
        """ContentKNN score: cosine of each item with the mean of the user's liked items."""
        out = np.full(len(items), np.nan, dtype=np.float32)
        h = self.knn_items[self.knn_ptr[urow]:self.knn_ptr[urow + 1]]
        if len(h) == 0:
            return out
        prof = _unit_rows(self.content[h]).mean(axis=0, dtype=np.float32)
        n = np.linalg.norm(prof)
        if not n > 1e-12:
            return out
        prof = (prof / np.clip(n, 1e-12, None)).astype(np.float32)
        return np.einsum("d,kd->k", prof, _unit_rows(self.content[items])).astype(np.float32)

    def features(self, urow: int, items, tt_score, rank, content_cos) -> np.ndarray:
        """[m, 13] float32 in FEATURE_COLS order; same values as build_ranker_table as of T2."""
        items = np.asarray(items, dtype=np.int64)
        m = len(items)
        f = {"tt_score": tt_score, "rank": rank, "content_cos": content_cos}
        it = self.item_feats[items]
        for j, c in enumerate(ITEM_COLS):
            f[c] = it[:, j]
        uf = self.user_feats[urow]
        for j, c in enumerate(USER_COLS):
            f[c] = np.full(m, uf[j], dtype=np.float32)
        hist_len = float(uf[0])

        # cat_share: history positives in the candidate's leaf / all history positives.
        leaf = self.leaf_path[items]
        a, b = self.cs_ptr[urow], self.cs_ptr[urow + 1]
        keys, counts = self.cs_leaf[a:b], self.cs_count[a:b]       # sorted by leaf
        same = np.zeros(m)
        if len(keys):
            at = np.clip(np.searchsorted(keys, leaf), 0, len(keys) - 1)
            same = np.where(keys[at] == leaf, counts[at], 0.0)
        ok = (leaf >= 0) & (hist_len > 0)
        f["cat_share"] = np.where(ok, same / (hist_len if hist_len > 0 else 1.0), np.nan)

        # last_item_cos: content cosine with the user's most recent liked item.
        cos = np.full(m, np.nan, dtype=np.float32)
        li = self.last_item[urow]
        good = self.has_text[items] & (li >= 0)
        if good.any():
            cos[good] = np.einsum("ij,ij->i", self.content[items[good]],
                                  np.broadcast_to(self.content[li], (int(good.sum()),
                                                                     self.content.shape[1])))
        f["last_item_cos"] = cos
        return np.column_stack([np.asarray(f[c], dtype=np.float32) for c in FEATURE_COLS])

    def rank(self, X: np.ndarray) -> np.ndarray:
        return score_ranker(self.booster, X, self.best_iteration)

    def rerank(self, base: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
        """Positions (into the ranker order) of the final top k: MMR, then rules if switched on."""
        top = mmr_batch(scores[None, :], base[None, :], self.content, k=k, lam=self.lam)[0]
        top = top[top >= 0]
        if self.use_rules:
            pad = np.full((1, k), -1, dtype=np.int64)
            pad[0, :len(top)] = top
            order = full_order(pad, np.ones((1, len(base)), dtype=bool))[0]
            new, _ = apply_rules(order[order >= 0], self.leaf_rules[base], self.is_cold[base],
                                 cap=self.cap, cold_floor=self.cold_floor, k=k)
            top = new[:k]
        return top

    # ------------------------------------------------------------------ request
    def recommend(self, user_id, k: int = 10) -> dict:
        """Top-k items for one known user, with scores and per-stage timings in ms."""
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not K_MIN <= k <= K_MAX:
            raise ValueError(f"k must be an integer from {K_MIN} to {K_MAX}, got {k!r}.")
        k = int(k)
        t0 = time.perf_counter()
        urow = self.user_index(user_id)
        items, tt, rank = self.retrieve(urow)
        t1 = time.perf_counter()
        X = self.features(urow, items, tt, rank, self.content_cos(urow, items))
        score = self.rank(X)
        order = np.lexsort((rank, -score.astype(np.float64)))     # high score first; tie: tt rank
        base, s_base, tt_base = items[order], score[order], tt[order]
        t2 = time.perf_counter()
        top = self.rerank(base, s_base, k)
        t3 = time.perf_counter()
        out = [{"item_id": str(self.item_ids[i]), "title": self.titles[i],
                "category": self.leaf_names[i], "is_cold": bool(self.is_cold[i]),
                "tt_score": float(tt_base[p]), "ranker_score": float(s_base[p])}
               for p, i in ((int(p), int(base[p])) for p in top)]
        def ms(a, b):
            return round((b - a) * 1000, 3)

        return {"user_id": user_id, "k": k, "items": out,
                "timings_ms": {"retrieval": ms(t0, t1), "rank": ms(t1, t2),
                               "rerank": ms(t2, t3), "total": ms(t0, t3)}}
