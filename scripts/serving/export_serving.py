"""Day 9a: export everything one request needs into artifacts/serving/ (+ serving_bundle.zip).

Usage (Colab, GPU runtime recommended, High-RAM):
    python scripts/serving/export_serving.py [--interim data/interim] [--artifacts artifacts]

Serves the final system of the Day 8 test (stage C) as of T2: the frozen Two-Tower
artifacts/final/two_tower_T2.pt -> the frozen ranker artifacts/test/ranker.json -> MMR at
rerank.mmr_lambda (rules only if rerank.use_rules). Nothing is trained, tuned or scored here, and
nothing in artifacts/test/ or artifacts/final/ is written. It prints counts only, never a metric.

Plain words
-----------
* The laptop has no full data and should not load torch. So this script pre-computes every number
  a request needs (user/item vectors, item and user features, histories, seen items) as compact
  numpy files. The laptop pipeline (novarec.serve.pipeline) only looks numbers up.
* Item and user feature columns are made by build_ranker_table itself (the same code that made the
  frozen test features), so the values cannot drift from it.
* parity file = 200 seeded test users with their frozen stage C top 10. scripts/serving/check_serving.py
  replays them through the live pipeline.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from novarec.data import split
from novarec.models.content_knn import ContentKNN
from novarec.models.popularity import CATALOG_WINDOW
from novarec.ranking.features import FEATURE_COLS, _path, build_ranker_table, category_codes
from novarec.serve.pipeline import ARRAYS, ITEM_COLS, USER_COLS, Pipeline

CUT = "T2"
EXPECTED_CATALOG = 300_656      # eligible test catalog, printed by final_test.py --prepare
N_PARITY = 200                  # test users replayed by check_serving.py
N_FEATURE_CHECK = 20            # real users whose live features are compared with the frozen ones
TOL = 1e-5
ONE_GB = 1024 ** 3
DUMMY_USER = "__export_dummy_user__"


def stop(msg: str):
    raise SystemExit(f"STOP: {msg}")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------- inputs
def input_paths(interim, art, stage_c: str) -> dict:
    interim, art = Path(interim), Path(art)
    test, feats = art / "test", art / "features"
    return {
        "interactions": interim / "interactions.parquet", "items": interim / "items.parquet",
        "cutoffs": art / "cutoffs.json", "item_index": feats / "item_index.json",
        "content T2": feats / CUT / "content.npy", "categories T2": feats / CUT / "categories.npz",
        "Two-Tower T2": art / "final" / f"two_tower_{CUT}.pt",
        "ranker": test / "ranker.json", "ranker meta": test / "ranker.json.meta.json",
        "test users": test / "users.json", "stage C lists": test / f"recs_{stage_c}.npy",
        "test candidates": test / f"candidates_{CUT}.parquet", "manifest": test / "manifest.json",
    }


def check_inputs(paths: dict) -> None:
    """Stop if an input file is missing or empty (Drive sometimes leaves 0-byte files)."""
    for name, p in paths.items():
        p = Path(p)
        if not p.exists():
            stop(f"{p} ({name}) is missing. Check that Google Drive is mounted and the file "
                 f"was made by an earlier day.")
        if p.stat().st_size == 0:
            stop(f"{p} ({name}) has 0 bytes. Google Drive probably did not finish uploading it; "
                 f"restore it (e.g. from its _last copy) before exporting.")
    print(f"Inputs: all {len(paths)} files exist and are non-empty.")


def check_catalog_size(n: int, expect: int | None = EXPECTED_CATALOG) -> None:
    """The served catalog must be the one the test used. expect=None switches this off (toy)."""
    if expect is not None and n != expect:
        stop(f"the eligible test catalog has {n:,} items, expected {expect:,} "
             f"(printed by final_test.py --prepare).")


def check_manifest(test_dir: Path, names) -> str:
    """The frozen files must still have the hashes written by final_test.py --prepare."""
    man = json.loads((test_dir / "manifest.json").read_text())
    for n in names:
        if man["files"].get(n) != sha256(test_dir / n):
            stop(f"{test_dir / n} does not match artifacts/test/manifest.json: the frozen test "
                 f"lists changed after --prepare.")
    print(f"Frozen test files match the manifest (prepared at commit {man['commit'][:12]}).")
    return man["commit"]


# ---------------------------------------------------------------------- arrays
def _csr(rows: np.ndarray, values: np.ndarray, n_rows: int):
    """rows must be sorted. Returns (ptr int64 [n_rows+1], values)."""
    ptr = np.zeros(n_rows + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.bincount(rows, minlength=n_rows))
    return ptr, values


def item_ids_of(item_index: dict) -> np.ndarray:
    ids = np.empty(len(item_index), dtype=object)
    for i, j in item_index.items():
        ids[j] = i
    return ids


def serving_arrays(inter, items, item_index, content, leaf_rules, cutoff, catalog_idx, knn,
                   user_ids, user_vecs, item_vecs) -> dict:
    """Every array of the bundle (pipeline.ARRAYS). No torch: the vectors are passed in.

    user_ids: the Two-Tower users (>= 1 usable positive before cutoff), in user_vecs order.
    knn: a ContentKNN fitted at the same cutoff (its history gives content_cos).
    """
    item_ids = item_ids_of(item_index)
    n_items, n_users = len(item_ids), len(user_ids)
    user_keys = pd.Index(list(user_ids))
    content = np.asarray(content, dtype=np.float32)

    # Item columns from build_ranker_table: one dummy user x every item (no user effect).
    t = build_ranker_table(pd.DataFrame({"user_id": DUMMY_USER, "item_id": item_ids}),
                           inter, items, as_of=cutoff)
    item_feats = t[list(ITEM_COLS)].to_numpy(np.float32)
    # User columns from build_ranker_table: every user x one item (no item effect).
    t = build_ranker_table(pd.DataFrame({"user_id": list(user_ids), "item_id": item_ids[0]}),
                           inter, items, as_of=cutoff)
    user_feats = t[list(USER_COLS)].to_numpy(np.float32)
    del t

    # Full-path leaf codes, exactly as build_ranker_table makes them (for cat_share).
    _, leaf_rows = category_codes(items)
    item_pos = pd.Index(items["item_id"]).get_indexer(item_ids)
    leaf_path = np.where(item_pos >= 0, leaf_rows[np.maximum(item_pos, 0)], -1)

    # History positives before the cutoff (every row, as build_ranker_table counts them).
    past = inter.loc[inter["ts"] < cutoff, ["user_id", "item_id", "ts", "label"]]
    pos = past[past["label"] == 1]
    pu = user_keys.get_indexer(pos["user_id"])
    pos, pu = pos[pu >= 0], pu[pu >= 0]

    # cat_share counts: (user, leaf) -> number of history positives, leaf >= 0 only.
    ppos = pd.Index(items["item_id"]).get_indexer(pos["item_id"])
    pleaf = np.where(ppos >= 0, leaf_rows[np.maximum(ppos, 0)], -1)
    n_leaf = int(max(leaf_rows.max(initial=-1), 0)) + 1
    keys, counts = np.unique(pu[pleaf >= 0].astype(np.int64) * n_leaf + pleaf[pleaf >= 0],
                             return_counts=True)
    cs_ptr, _ = _csr(keys // n_leaf, None, n_users)
    cs_leaf, cs_count = (keys % n_leaf).astype(np.int32), counts.astype(np.int32)

    # last_item: content row of the most recent positive (tie in time: largest item_id);
    # -1 if it has no content row or empty text (build_ranker_table gives NaN then).
    h = pd.DataFrame({"u": pu, "ts": pos["ts"].to_numpy(np.float64),
                      "iid": pos["item_id"].to_numpy()})
    h = h.sort_values(["ts", "iid"], kind="mergesort").drop_duplicates("u", keep="last")
    row = np.array([item_index.get(i, -1) for i in h["iid"]], dtype=np.int64)
    has_text = np.einsum("ij,ij->i", content, content) > 0
    row[(row >= 0) & ~has_text[np.maximum(row, 0)]] = -1
    last_item = np.full(n_users, -1, dtype=np.int32)
    last_item[h["u"].to_numpy()] = row

    # Seen = any event before the cutoff, kept only if it is in the catalog (else never shown).
    in_cat = np.zeros(n_items, dtype=bool)
    in_cat[catalog_idx] = True
    su = user_keys.get_indexer(past["user_id"])
    si = past["item_id"].map(item_index).to_numpy(dtype=np.float64)
    ok = (su >= 0) & ~np.isnan(si)
    seen = pd.DataFrame({"u": su[ok], "i": si[ok].astype(np.int64)})
    seen = seen[in_cat[seen["i"].to_numpy()]].drop_duplicates().sort_values(["u", "i"])
    seen_ptr, seen_items = _csr(seen["u"].to_numpy(), seen["i"].to_numpy(np.int32), n_users)

    # ContentKNN history (its own order, so the mean is computed the same way).
    lists = []
    for u in user_ids:
        r = knn.hist_range.get(u)
        lists.append(knn.hist_items[r[0]:r[1]] if r is not None else np.zeros(0, np.int64))
    knn_ptr = np.zeros(n_users + 1, dtype=np.int64)
    knn_ptr[1:] = np.cumsum([len(x) for x in lists])
    knn_items = (np.concatenate(lists) if lists else np.zeros(0)).astype(np.int32)

    return {
        "item_vecs": np.asarray(item_vecs, dtype=np.float32),
        "catalog_idx": np.asarray(catalog_idx, dtype=np.int32),
        "user_ids": np.array([str(u) for u in user_ids], dtype=str),
        "user_vecs": np.asarray(user_vecs, dtype=np.float32), "content": content,
        "item_feats": item_feats, "leaf_path": leaf_path.astype(np.int32),
        "leaf_rules": np.asarray(leaf_rules, dtype=np.int32),
        "is_cold": item_feats[:, ITEM_COLS.index("is_cold")] == 1,
        "user_feats": user_feats, "seen_ptr": seen_ptr, "seen_items": seen_items,
        "knn_ptr": knn_ptr, "knn_items": knn_items, "catshare_ptr": cs_ptr,
        "catshare_leaf": cs_leaf, "catshare_count": cs_count, "last_item": last_item,
    }


def items_meta_table(items: pd.DataFrame, item_ids: np.ndarray) -> pd.DataFrame:
    """item_id, title, leaf_name (last category name) in item row order."""
    it = items.drop_duplicates("item_id").set_index("item_id").reindex(list(item_ids))
    title = it["title"] if "title" in it else pd.Series(None, index=it.index)
    cats = it["categories"] if "categories" in it else pd.Series(None, index=it.index)
    leaf = [(_path(v)[-1] if _path(v) else "") for v in cats]
    return pd.DataFrame({"item_id": [str(i) for i in item_ids],
                         "title": [("" if pd.isna(t) else str(t)) for t in title],
                         "leaf_name": leaf})


def ranker_meta_from(ranker_path, meta_path) -> dict:
    """Feature order and best iteration; the booster's own record must agree."""
    best = int(json.loads(Path(meta_path).read_text())["info"]["best_iteration"])
    booster = xgb.Booster(model_file=str(ranker_path))
    attr = booster.attr("best_iteration")
    if attr is not None and int(attr) != best:
        stop(f"{ranker_path} says best iteration {attr}, {meta_path} says {best}.")
    n_trees = booster.num_boosted_rounds()
    if n_trees <= best:
        stop(f"{ranker_path} has {n_trees} trees, fewer than best iteration {best} + 1.")
    print(f"Ranker: best iteration {best} (0-based), {n_trees} trees saved; serving uses trees "
          f"0..{best} only.")
    return {"feature_cols": list(FEATURE_COLS), "best_iteration": best, "n_trees": n_trees,
            "xgboost": xgb.__version__}


def parity_set(users, recs_c, item_ids, known_users, n: int, seed: int, k: int) -> dict:
    """n seeded test users that have a stage C list, with their frozen top k (item ids)."""
    has = (recs_c[:, :k] >= 0).any(axis=1)
    missing = [u for u, h in zip(users, has) if h and u not in known_users]
    if missing:
        stop(f"{len(missing)} test users have a stage C list but no user vector (e.g. "
             f"{missing[:3]}).")
    rows = np.flatnonzero(has)
    print(f"Test users with a stage C list: {len(rows):,} of {len(users):,}.")
    pick = np.random.default_rng(seed).choice(rows, size=min(n, len(rows)), replace=False)
    top = [[str(item_ids[i]) for i in recs_c[r, :k] if i >= 0] for r in pick]
    return {"seed": seed, "k": k, "users": [users[r] for r in pick], "top10": top}


def write_bundle(out, arrays: dict, items_meta: pd.DataFrame, ranker_path, ranker_meta: dict,
                 settings: dict, parity: dict) -> None:
    """Write the bundle in the format Pipeline reads (also used by the toy tests)."""
    if set(arrays) != set(ARRAYS):
        raise ValueError(f"arrays differ from pipeline.ARRAYS: "
                         f"{sorted(set(arrays) ^ set(ARRAYS))}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, a in arrays.items():
        np.save(out / f"{name}.npy", a, allow_pickle=False)
    items_meta.to_parquet(out / "items_meta.parquet", index=False)
    shutil.copyfile(ranker_path, out / "ranker.json")
    for name, obj in (("ranker_meta", ranker_meta), ("settings", settings), ("parity", parity)):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2))


# ---------------------------------------------------------------------- checks
def compare_features(live: np.ndarray, ref: np.ndarray, tol: float = TOL) -> list[dict]:
    """Per feature: rows where NaN differs, largest difference elsewhere, ok flag."""
    out = []
    for j, c in enumerate(FEATURE_COLS):
        a, b = live[:, j].astype(np.float64), ref[:, j].astype(np.float64)
        nan_diff = int((np.isnan(a) != np.isnan(b)).sum())
        both = ~np.isnan(a) & ~np.isnan(b)
        diff = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
        out.append({"feature": c, "nan_mismatch": nan_diff, "max_diff": diff,
                    "ok": nan_diff == 0 and diff <= tol})
    return out


def feature_check(pipe: Pipeline, cands: pd.DataFrame, users, inter, items, content,
                  item_index, cutoff) -> None:
    """Live features vs the frozen way (build_ranker_table on the frozen candidate rows)."""
    rows = cands[cands["user_id"].isin(set(users))]
    rows = rows.sort_values(["user_id", "rank"], kind="mergesort").reset_index(drop=True)
    ref = build_ranker_table(rows, inter, items, as_of=cutoff, content=content,
                             item_index=item_index)
    live, same_order = [], 0
    for u, g in rows.groupby("user_id", sort=False):
        urow = pipe.user_index(u)
        it = g["item_id"].map(item_index).to_numpy(np.int64)
        tt = (pipe.item_vecs[it] * pipe.user_vecs[urow]).sum(axis=-1).astype(np.float32)
        live.append(pipe.features(urow, it, tt, g["rank"].to_numpy(np.float32),
                                  pipe.content_cos(urow, it)))
        same_order += int(np.array_equal(pipe.retrieve(urow)[0], it))
    res = compare_features(np.vstack(live), ref[list(FEATURE_COLS)].to_numpy(np.float32))
    print(f"\nFeature check on {rows['user_id'].nunique()} real test users ({len(rows):,} rows), "
          f"live vs frozen (tt_score/content_cos vs the candidates file, the rest vs "
          f"build_ranker_table), tolerance {TOL}:")
    for r in res:
        print(f"  {r['feature']:>22}: NaN mismatches {r['nan_mismatch']}, largest diff "
              f"{r['max_diff']:.2e}  {'PASS' if r['ok'] else 'FAIL'}")
    print(f"Live Two-Tower top {pipe.k_ret} equals the frozen candidate order for {same_order} "
          f"of {rows['user_id'].nunique()} users (information; near-ties may swap).")
    if not all(r["ok"] for r in res):
        stop("live features differ from the frozen ones.")


def report_sizes(out: Path) -> int:
    files = sorted((p for p in out.iterdir() if p.is_file()), key=lambda p: p.name)
    total = sum(p.stat().st_size for p in files)
    print(f"\nFiles in {out}:")
    for p in files:
        print(f"  {p.name:>22}: {p.stat().st_size / 1e6:9.1f} MB")
    print(f"  {'total':>22}: {total / 1e6:9.1f} MB")
    if total > ONE_GB:
        big = sorted(files, key=lambda p: -p.stat().st_size)[:3]
        print("Above 1 GB. Largest files: " + "; ".join(
            f"{p.name} {p.stat().st_size / total:.0%}" for p in big))
    return total


def zip_bundle(out: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():
                z.write(p, arcname=f"{out.name}/{p.name}")
    print(f"Saved {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB). Unzip it into "
          f"artifacts/ so that artifacts/{out.name}/settings.json exists.")


# ---------------------------------------------------------------------- Two-Tower (torch)
def two_tower_vectors(model):
    """(item vectors for ALL items in item_index order, user ids, user vectors), float32.
    Catalog rows come from item_embeddings(), the same call the frozen run used."""
    import torch

    item_vecs = np.zeros((model.n_items, model.params["dim"]), dtype=np.float32)
    item_vecs[model.catalog_idx] = model.item_embeddings()
    rest = np.setdiff1d(np.arange(model.n_items), model.catalog_idx)
    model.model.eval()
    with torch.no_grad():
        for s in range(0, len(rest), 65536):
            idx = rest[s:s + 65536]
            unk = torch.as_tensor(~model.trained[idx], device=model.device)
            v = model.model.item_vec(torch.as_tensor(idx, device=model.device), unk)
            item_vecs[idx] = v.cpu().numpy()
        n = len(model.users)
        user_vecs = np.zeros((n, model.params["dim"]), dtype=np.float32)
        for s in range(0, n, 4096):
            user_vecs[s:s + 4096] = model._user_vecs(np.arange(s, min(s + 4096, n))).cpu().numpy()
    return item_vecs, list(model.users), user_vecs


# ---------------------------------------------------------------------- main
def export(interim: str = "data/interim", artifacts: str = "artifacts",
           expect_catalog: int | None = EXPECTED_CATALOG, cfg: dict | None = None,
           final_path=None, commit: str | None = None) -> Path:
    """The real run uses the defaults. Toy tests pass their own cfg / final.yaml / commit and
    expect_catalog=None."""
    import faiss

    from scripts.evaluation import final_test as ft
    from scripts.ranking import run_rerank as rs
    from scripts.retrieval import run_mf_bpr as rm
    from scripts.retrieval import train_windows as tw

    art = Path(artifacts)
    test_dir = art / "test"
    cfg = tw.load_final(final_path or tw.FINAL_YAML, cfg)
    lam = float(cfg["rerank"]["mmr_lambda"])
    stage = rs.stage_c(lam)
    print(f"=== Export the serving files: stage {stage} as of {CUT} (no training, no scoring) ===")
    paths = input_paths(interim, art, stage)
    check_inputs(paths)
    test_commit = check_manifest(test_dir, [paths["stage C lists"].name, "users.json"])

    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    cutoff = cutoffs[CUT]
    catalog = split.eligible_catalog(items, cutoffs, CATALOG_WINDOW[CUT])
    catalog_idx = np.array([item_index[i] for i in catalog], dtype=np.int64)
    print(f"Items: {len(item_index):,}; eligible test catalog: {len(catalog_idx):,}.")
    check_catalog_size(len(catalog_idx), expect_catalog)
    content = np.load(paths["content T2"])
    leaf_rules = np.load(paths["categories T2"])["leaf"]

    model = ft.load_two_tower(inter, items, cutoffs, CUT, item_index, cfg, art, feats,
                              verbose=True)
    if not np.array_equal(model.catalog_idx, catalog_idx):
        stop("the Two-Tower catalog differs from the eligible test catalog.")
    item_vecs, user_ids, user_vecs = two_tower_vectors(model)
    del model
    print(f"Two-Tower users (>= 1 usable positive before {CUT}): {len(user_ids):,}.")
    knn = ContentKNN().fit(inter, items, cutoffs=cutoffs, window=CUT, item_index=item_index,
                           features_dir=feats)

    arrays = serving_arrays(inter, items, item_index, content, leaf_rules, cutoff, catalog_idx,
                            knn, user_ids, user_vecs, item_vecs)
    item_ids = item_ids_of(item_index)
    print(f"Cold items in the catalog: {int(arrays['is_cold'][catalog_idx].sum()):,}; seen "
          f"pairs kept: {len(arrays['seen_items']):,}.")
    ranker_meta = ranker_meta_from(paths["ranker"], paths["ranker meta"])
    users = json.loads(paths["test users"].read_text())
    parity = parity_set(users, np.load(paths["stage C lists"]), item_ids, set(user_ids),
                        N_PARITY, int(cfg["seed"]), int(cfg["eval"]["k_rank"]))
    dirty = None
    if commit is None:
        try:
            commit, dirty = ft.git_state()
        except Exception:   # noqa: BLE001 - not a git clone: still export, but say so
            commit = "unknown"
    rc = cfg["rerank"]
    settings = {
        "stage": stage, "as_of": CUT, "T2": cutoff, "made": dt.datetime.now().isoformat(
            timespec="seconds"), "git_commit": commit, "git_dirty": dirty,
        "frozen_test_commit": test_commit, "seed": int(cfg["seed"]),
        "k_retrieval": int(cfg["ranker"]["n_candidates"]), "k_rank": int(cfg["eval"]["k_rank"]),
        "mmr_lambda": lam, "use_rules": bool(rc["use_rules"]),
        "category_cap": int(rc["category_cap"]), "cold_floor": bool(rc["cold_floor"]),
        "versions": {"xgboost": xgb.__version__, "numpy": np.__version__,
                     "faiss": faiss.__version__},
        "counts": {"items": len(item_ids), "catalog": len(catalog_idx), "users": len(user_ids)},
    }
    out = art / "serving"
    if out.exists():
        shutil.rmtree(out)          # this script's own output folder only
    write_bundle(out, arrays, items_meta_table(items, item_ids), paths["ranker"], ranker_meta,
                 settings, parity)
    del arrays

    pipe = Pipeline(out)
    feature_check(pipe, pd.read_parquet(paths["test candidates"]),
                  parity["users"][:N_FEATURE_CHECK], inter, items, content, item_index, cutoff)
    report_sizes(out)
    zip_bundle(out, art / "serving_bundle.zip")
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    export(a.interim, a.artifacts)
