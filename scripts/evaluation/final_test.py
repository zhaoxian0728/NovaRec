"""Day 8b: the final TEST, scored once. Three modes, one shared pipeline.

Usage:  python scripts/evaluation/final_test.py --rehearse | --prepare | --score [--i-know-this-is-the-test]
                                     [--interim data/interim] [--artifacts artifacts]
Always reads configs/final.yaml merged on configs/default.yaml. Nothing is tuned here.

Plain words
-----------
* rehearsal = the whole pipeline run on VALIDATION (models trained before T1, scored on
  [T1, T2)). It must reproduce the numbers we already know; only then may the test run.
* prepare = the same pipeline on the TEST window (models trained before T2, users with a target
  at or after T2). It builds and freezes every recommendation list but computes NO metric.
* score = load the frozen lists and score them once with the shared evaluate().
* fingerprint = a hash of everything a saved piece was made from (git commit, final.yaml,
  settings, input files). A piece is reused only if its fingerprint is the same.

Pipeline (only the window changes):
  1. ranker: Day 7b procedure (users with >= 1 positive among their 100 candidates, seeded 10%
     user hold-out, early stopping, final.yaml params);
  2. retrievers, top 100, seen removed, full eligible catalog: Popularity, ContentKNN, MF+BPR
     (exactly final.mf_fixed_epochs epochs, no early stopping, last weights, resumable) and the
     frozen Two-Tower from artifacts/final/;
  3. Two-Tower candidates (test: export_candidates; rehearsal: candidates_T1.parquet);
  4. stages A = Two-Tower order, B = ranker, C = B + MMR, D = C + rules (D for comparison only).
Every list keeps ALL evaluation users in the same order; a user without candidates is a row of
-1 (no fallback list). The evaluation users decide whom to score; they are never a feature.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRanker

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.config import ROOT
from novarec.data import split
from novarec.eval.bootstrap import paired_bootstrap_diff
from novarec.eval.diversity import beyond_accuracy, cold_share
from novarec.eval.evaluate import compare, evaluate
from novarec.models.content_knn import ContentKNN
from novarec.models.mf_bpr import MFBPR
from novarec.models.popularity import CATALOG_WINDOW, Popularity
from novarec.models.two_tower import TwoTower
from novarec.ranking.xgb_ranker import rerank_candidates, train_ranker
from novarec.utils.seed import set_seed
from scripts.ranking import run_ranker as rr
from scripts.ranking import run_rerank as rs
from scripts.retrieval import run_ablation as ra
from scripts.retrieval import run_baselines as rb
from scripts.retrieval import run_mf_bpr as rm
from scripts.retrieval import run_popularity as rp
from scripts.retrieval import train_windows as tw

RETRIEVERS = ("Popularity", "ContentKNN", "MFBPR", "TwoTower")
STAGE_A, STAGE_B = rr.STAGE_A, rr.STAGE_B
SLICES4 = ("all", "cold", "longtail", "warm")

# Known validation numbers (reports/notes.md, Days 3f, 4 and 6a) and their tolerances.
KNOWN_R100 = {"Popularity": (0.0279, 0.0, 0.0, 0.0530),
              "ContentKNN": (0.0146, 0.0227, 0.0141, 0.0118),
              "TwoTower": (0.0495, 0.0096, 0.0022, 0.0922)}
KNOWN_TOL = 1e-4
MF_KNOWN = {"all": (0.0169, 0.002), "warm": (0.0326, 0.004)}   # (value, tolerance): retrained
TOL_A, TOL_BCD = 1e-4, 3e-4      # stage A is exact; B/C/D allow small xgboost differences
REHEARSAL_CAND_MAX_DIFF = 0.01   # share of users whose old T1 candidates may differ (GPU rounding)
EXPECTED_KEPT = {"rehearse": (2839, 35945), "test": (3371, 43584)}   # ranker users kept / total
EXPECTED_TEST_USERS, EXPECTED_TEST_COLD_USERS = 10_174, 1_625         # Day 2 split numbers

WINDOWS = {   # the ONLY difference between rehearsal and test
    "rehearse": {"ranker_cands": "candidates_T0.parquet", "label_window": "ranker_A",
                 "cut": "T1", "eval_window": "validation", "out": "rehearsal",
                 "cands": "candidates_T1.parquet"},
    "test": {"ranker_cands": "candidates_T1.parquet", "label_window": "ranker_B",
             "cut": "T2", "eval_window": "test", "out": "test", "cands": None},
}
OUTPUTS = ("test_retrieval.csv", "test_stages.csv", "test_criteria.csv",
           "figures/test_retrieval.png", "figures/test_stages.png")


# ---------------------------------------------------------------------- small helpers
def stop(msg: str):
    raise SystemExit(f"STOP: {msg}")


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


@contextlib.contextmanager
def silenced(on: bool):
    """Hide the printout of a chatty helper (used by --prepare, which prints counts only)."""
    if on:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    else:
        yield


def git_state(repo=ROOT) -> tuple[str, bool]:
    """(commit, dirty). dirty = uncommitted changes to TRACKED files in src/, scripts/ or
    configs/ (data/ and artifacts/ are Drive symlinks on Colab, so they are not checked)."""
    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True,
                              check=True).stdout.strip()
    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", "src", "scripts",
                "configs")
    return commit, bool(dirty)


def resolve_commit(commit: str | None, repo=ROOT) -> str:
    """The commit that describes the code. Toy tests pass it in; otherwise it is read from git
    and the run refuses if src/, scripts/ or configs/ have uncommitted changes."""
    if commit is not None:
        return commit
    try:
        c, dirty = git_state(repo)
    except (OSError, subprocess.CalledProcessError) as e:
        stop(f"cannot read the git commit ({e}). Run from a git clone of the repo.")
    if dirty:
        stop("tracked files in src/, scripts/ or configs/ have uncommitted changes, so the git "
             "commit would not describe the code. Commit or discard them, then run again.")
    return c


def current_commit(repo=ROOT) -> str:
    """For --score, which only reads frozen lists: the commit, or 'unknown'."""
    try:
        c, dirty = git_state(repo)
        return c + (" (with uncommitted changes)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------------- cached pieces
def _meta(p: Path) -> Path:
    return p.with_name(p.name + ".meta.json")


def is_fresh(p: Path, fp: str) -> bool:
    """True if `p` exists and was made with exactly this fingerprint."""
    m = _meta(p)
    if not (p.exists() and m.exists()):
        return False
    try:
        return json.loads(m.read_text()).get("fingerprint") == fp
    except json.JSONDecodeError:
        return False


def mark(p: Path, fp: str, commit: str, **extra) -> None:
    """Write the piece's meta file, after the piece itself is completely written."""
    _meta(p).write_text(json.dumps({"fingerprint": fp, "commit": commit, "made": now(),
                                    **extra}, indent=2))


def say_piece(name: str, reused: bool) -> None:
    print(f"{'reusing' if reused else 'building'} {name}"
          f"{' (same settings and commit)' if reused else ''}")


# ---------------------------------------------------------------------- models
def load_two_tower(inter, items, cutoffs, cut, item_index, cfg, art: Path, feats, verbose):
    """The frozen Two-Tower from artifacts/final/ (never retrained, never copied). Its settings
    are checked by TwoTower itself; its epoch count is checked here."""
    params = dict(cfg["models"]["two_tower"], epochs=int(cfg["final"]["fixed_epochs"]))
    path = art / "final" / f"two_tower_{cut}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/retrieval/train_windows.py (Day 6b).")
    model = TwoTower().fit(inter, items, cutoffs=cutoffs, window=cut, item_index=item_index,
                           params=params, seed=cfg["seed"], ckpt_dir=art / "final",
                           from_checkpoint=True, features_dir=feats, verbose=verbose)
    if model.best_epoch + 1 != params["epochs"]:
        stop(f"{path} is from epoch {model.best_epoch + 1}, but final.fixed_epochs is "
             f"{params['epochs']}.")
    return model


def mf_fingerprint(cfg, cutoffs, cut, commit, data_hashes) -> str:
    params = dict(cfg["models"]["mf_bpr"], epochs=int(cfg["final"]["mf_fixed_epochs"]))
    return text_hash({"commit": commit, "params": params, "seed": cfg["seed"], "window": cut,
                      "cutoff": cutoffs[cut], "data": data_hashes})


def train_mf(inter, items, cutoffs, cut, item_index, cfg, folder: Path, fp: str, commit: str,
             verbose: bool = True) -> MFBPR:
    """MF+BPR on positives before cutoffs[cut]: exactly final.mf_fixed_epochs epochs, no early
    stopping, weights after the last epoch. Settings stay models.mf_bpr. Writes mf.pt /
    mf_last.pt in `folder` (never artifacts/mf.pt). Reuses a finished run and resumes a partial
    one only if mf_settings.json has the same fingerprint (settings AND git commit)."""
    epochs = int(cfg["final"]["mf_fixed_epochs"])
    params = dict(cfg["models"]["mf_bpr"], epochs=epochs)
    folder.mkdir(parents=True, exist_ok=True)
    side, last_p, best_p = folder / "mf_settings.json", folder / "mf_last.pt", folder / "mf.pt"
    same = side.exists() and json.loads(side.read_text()).get("fingerprint") == fp
    last = ra._read(last_p) if same else None
    done = len(last["history"]) if last is not None else 0
    common = {"cutoffs": cutoffs, "window": cut, "item_index": item_index, "params": params,
              "seed": cfg["seed"], "ckpt_dir": folder, "verbose": verbose}
    if done == epochs and best_p.exists():
        print(f"MF+BPR: reusing the finished {epochs}-epoch run (same settings and commit).")
        model = MFBPR().fit(inter, items, from_checkpoint=True, **common)
        if model.best_epoch + 1 != epochs:
            stop(f"{best_p} is from epoch {model.best_epoch + 1}, expected {epochs}.")
        return model
    resume = 0 < done < epochs
    if not resume:                      # start clean: never resume someone else's checkpoint
        for p in (last_p, best_p):
            p.unlink(missing_ok=True)
        side.write_text(json.dumps({"fingerprint": fp, "commit": commit, "params": params,
                                    "made": now()}, indent=2))
    print(f"MF+BPR: training {epochs} epochs, no early stopping"
          f"{f' (resuming after epoch {done})' if resume else ''}.")
    model = MFBPR().fit(inter, items, eval_fn=None, resume=resume, **common)
    if len(model.history) != epochs:
        stop(f"MF+BPR ran {len(model.history)} epochs, expected exactly {epochs}.")
    return model


# ---------------------------------------------------------------------- checks on lists
def same_item_sets(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per user: True if both rows hold the same items (-1 padding included; empty == empty)."""
    w = max(a.shape[1], b.shape[1])
    pad = [np.pad(x, ((0, 0), (0, w - x.shape[1])), constant_values=-1) for x in (a, b)]
    return (np.sort(pad[0], axis=1) == np.sort(pad[1], axis=1)).all(axis=1)


def check_candidates(tt_recs, cand_recs, max_share: float) -> int:
    """Two-Tower top 100 vs the candidate file, per user. Returns the number of users that
    differ; stops if that is more than max_share of the users (0 = must be exact)."""
    n = len(tt_recs)
    n_diff = int((~same_item_sets(tt_recs, cand_recs)).sum())
    allowed = int(np.floor(max_share * n))
    ok = n_diff <= allowed
    print(f"Check: Two-Tower top-100 item set equals the candidate file: {n_diff:,} of {n:,} "
          f"users differ (allowed {allowed:,}): {'PASS' if ok else 'FAIL'}")
    if not ok:
        stop("the Two-Tower lists do not match the candidate file.")
    return n_diff


def check_stage_items(stages: dict) -> None:
    ref = stages[STAGE_B]
    bad = [s for s, r in stages.items() if not same_item_sets(r, ref).all()]
    print(f"Check: stages A-D hold the same items for every user: {'FAIL' if bad else 'PASS'}")
    if bad:
        stop(f"re-ranking changed the candidate sets ({', '.join(bad)}).")


def make_stages(ranked, user_ids, item_index, content, leaf, cold_mask, cfg) -> dict:
    """A = Two-Tower order, B = ranker order, C = B + MMR at rerank.mmr_lambda, D = C + rules.
    Each keeps all candidates; a user without candidates stays a row of -1."""
    k_ret, k = cfg["eval"]["k_retrieval"], cfg["eval"]["k_rank"]
    rc, lam = cfg["rerank"], float(cfg["rerank"]["mmr_lambda"])
    cap = int(rc["category_cap"])
    base = rr.to_recs(ranked, "ranker_rank", user_ids, item_index, k_ret)
    stages = {STAGE_A: rr.to_recs(ranked, "tt_rank", user_ids, item_index, k_ret), STAGE_B: base}
    scores = rs.score_matrix(ranked, user_ids, base.shape[1])
    valid = base >= 0
    leaf_pos = np.where(valid, leaf[np.clip(base, 0, None)], 0)
    cold_pos = valid & cold_mask[np.clip(base, 0, None)]
    top, order_c = rs.stage_c_order(scores, base, content, lam, k)
    rs.check_mmr_agrees(scores, base, content, top, lam, k, cfg["seed"])
    stages[rs.stage_c(lam)] = rs.to_items(base, order_c)
    order_d, counts, filled = rs.stage_d_order(order_c, leaf_pos, cold_pos, cap,
                                               bool(rc["cold_floor"]), k)
    stages[rs.stage_d(lam)] = rs.to_items(base, order_d)
    rs.check_cap(stages[rs.stage_d(lam)], leaf, filled, cap, k, counts)
    return stages


# ---------------------------------------------------------------------- shared pipeline
def build(mode: str, interim: str, artifacts: str, cfg: dict, final_path, commit: str,
          expect: bool = True) -> dict:
    """Run the shared pipeline for one window and save every piece in artifacts/<out>/.
    Prints no metric. mode 'test' prints counts only (no settings, losses or scores)."""
    W, art = WINDOWS[mode], Path(artifacts)
    quiet = mode == "test"
    out = art / W["out"]
    out.mkdir(parents=True, exist_ok=True)
    cut, k_ret = W["cut"], cfg["eval"]["k_retrieval"]
    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    as_of = rr.WINDOW_CUT[W["label_window"]]
    item_ids = np.empty(len(item_index), dtype=object)
    for i, j in item_index.items():
        item_ids[j] = i
    content = {w: rr.load_content(feats, w) for w in sorted({as_of, cut})}
    with silenced(quiet):
        for w, c in content.items():
            rr.check_inputs(items, c, item_index, w)
    leaf = np.load(Path(feats) / cut / "categories.npz")["leaf"]

    # Fingerprints: git commit + final.yaml + settings + every input file.
    data_files = {"interactions": Path(interim) / "interactions.parquet",
                  "items": Path(interim) / "items.parquet", "cutoffs": art / "cutoffs.json",
                  "item_index": Path(feats) / "item_index.json"}
    data_hashes = {k: sha256(p) for k, p in data_files.items()}
    other = [Path(feats) / as_of / "content.npy", Path(feats) / cut / "content.npy",
             Path(feats) / cut / "categories.npz", art / W["ranker_cands"],
             art / "final" / f"two_tower_{cut}.pt"] + ([art / W["cands"]] if W["cands"] else [])
    for p in other:
        if not p.exists():
            raise FileNotFoundError(f"{p} not found (needed by the {mode} pipeline).")
    fp = text_hash({"commit": commit, "final_yaml": sha256(final_path), "cfg": cfg,
                    "mode": mode, "data": data_hashes,
                    "inputs": {f"{p.parent.name}/{p.name}": sha256(p) for p in other}})
    mf_fp = mf_fingerprint(cfg, cutoffs, cut, commit, data_hashes)

    # Evaluation users (whom to score). Their targets are never saved or printed here.
    prep = rp.prepare_window(inter, items, item_index, cutoffs, W["eval_window"], cfg,
                             cut_name=cut)
    users = prep["user_ids"]
    n_cold_users = sum(any(prep["cold_mask"][i] for i in t) for t in prep["targets"])
    n_catalog = len(split.eligible_catalog(items, cutoffs, CATALOG_WINDOW[cut]))
    print(f"Evaluation users: {len(users):,}; users with a cold target: {n_cold_users:,}; "
          f"eligible catalog: {n_catalog:,} items.")
    if mode == "test" and expect and (len(users), n_cold_users) != (EXPECTED_TEST_USERS,
                                                                     EXPECTED_TEST_COLD_USERS):
        stop(f"expected {EXPECTED_TEST_USERS:,} test users and {EXPECTED_TEST_COLD_USERS:,} with "
             f"a cold target (Day 2 split), got {len(users):,} and {n_cold_users:,}.")
    users_p = out / "users.json"
    if is_fresh(users_p, fp):
        if json.loads(users_p.read_text()) != list(users):
            stop(f"{users_p} holds a different user list for the same fingerprint.")
    else:
        users_p.write_text(json.dumps(list(users)))
        mark(users_p, fp, commit)

    # 1. Ranker.
    rk_p = out / "ranker.json"
    if is_fresh(rk_p, fp):
        say_piece("ranker", True)
        ranker = XGBRanker()
        ranker.load_model(rk_p)
        info = json.loads(_meta(rk_p).read_text())["info"]
    else:
        say_piece("ranker", False)
        with silenced(quiet):
            train = rr.training_table(inter, items, pd.read_parquet(art / W["ranker_cands"]),
                                      cutoffs, item_index, content[as_of], cfg,
                                      EXPECTED_KEPT[mode] if expect else None,
                                      window=W["label_window"])
            rr.check_features(train, as_of)
        if quiet:   # the kept-user line again, as counts only
            print(f"Ranker training users kept: {train['user_id'].nunique():,}.")
        ranker, info = train_ranker(train, cfg)
        del train
        info = {key: v for key, v in info.items() if not key.endswith("_ids")}
        ranker.save_model(rk_p)
        mark(rk_p, fp, commit, info=info)
    print(f"Ranker: best iteration {info['best_iteration']} (0-based); train users "
          f"{info['train_users']:,}, hold-out users {info['holdout_users']:,}.")
    if not quiet:
        k = cfg["eval"]["k_rank"]
        print(f"Hold-out NDCG@{k} inside the candidate lists (label window, not the scoring "
              f"window): Two-Tower order {info[f'holdout_ndcg@{k}_two_tower']:.4f}, ranker "
              f"{info[f'holdout_ndcg@{k}_ranker']:.4f}")

    # 2. Retrievers (fitting Popularity/ContentKNN is cheap; MF/Two-Tower load or resume).
    kw = {"cutoffs": cutoffs, "window": cut, "item_index": item_index, "seed": cfg["seed"],
          "features_dir": feats}
    models = {"Popularity": Popularity().fit(inter, items, **kw),
              "ContentKNN": ContentKNN().fit(inter, items, **kw)}
    models["MFBPR"] = train_mf(inter, items, cutoffs, cut, item_index, cfg, out, mf_fp, commit,
                               verbose=not quiet)
    if quiet:
        print(f"MF+BPR: {len(models['MFBPR'].history)} epochs done.")
    models["TwoTower"] = load_two_tower(inter, items, cutoffs, cut, item_index, cfg, art, feats,
                                        verbose=not quiet)
    recs = {}
    for name, model in models.items():
        p = out / f"recs_{name}.npy"
        reused = is_fresh(p, fp)
        say_piece(f"recs_{name}", reused)
        if reused:
            recs[name] = np.load(p)
        else:
            recs[name] = model.recommend(users, k_ret, prep["seen"])
            np.save(p, recs[name])
            mark(p, fp, commit)

    # 3. Two-Tower candidates.
    if W["cands"] is None:
        cand_p = out / f"candidates_{cut}.parquet"
        if not is_fresh(cand_p, fp):
            tw.export_candidates(models["TwoTower"], models["ContentKNN"], users, prep["seen"],
                                 int(cfg["ranker"]["n_candidates"]), cand_p, item_ids,
                                 recs["TwoTower"])
            mark(cand_p, fp, commit)
        max_diff = 0.0                                   # same recommend() call: exact
    else:
        cand_p, max_diff = art / W["cands"], REHEARSAL_CAND_MAX_DIFF
    cands = pd.read_parquet(cand_p)
    cand_recs = rr.to_recs(cands, "rank", users, item_index, k_ret)
    n_cands = (cand_recs >= 0).sum(axis=1)
    print(f"Users with no candidates: {int((n_cands == 0).sum()):,}; users with fewer than "
          f"{k_ret} candidates: {int((n_cands < k_ret).sum()):,}.")
    check_candidates(recs["TwoTower"], cand_recs, max_diff)

    # 4. Ranker scores and stages A-D.
    ranked_p = out / "ranked.parquet"
    if is_fresh(ranked_p, fp):
        ranked = pd.read_parquet(ranked_p)
    else:
        vt = rr.validation_table(inter, items, cands, cutoffs, item_index, content[cut],
                                 as_of=cutoffs[cut])
        with silenced(quiet):
            rr.check_features(vt, cut)
        ranked = rerank_candidates(ranker, vt)
        del vt
        ranked.to_parquet(ranked_p, index=False)
        mark(ranked_p, fp, commit)
    with silenced(quiet):
        stages = make_stages(ranked, users, item_index, content[cut], leaf, prep["cold_mask"],
                             cfg)
    check_stage_items(stages)
    for name, r in stages.items():
        p = out / f"recs_{name}.npy"
        if is_fresh(p, fp):
            if not np.array_equal(np.load(p), r):
                stop(f"{p} differs from a rebuild with the same fingerprint.")
        else:
            np.save(p, r)
            mark(p, fp, commit)
        recs[name] = r
    return {"prep": prep, "recs": recs, "users": users, "n_catalog": n_catalog, "feats": feats,
            "cut": cut, "out": out, "cutoffs": cutoffs, "n_cold_users": n_cold_users}


# ---------------------------------------------------------------------- scoring
def evaluate_lists(recs: dict, prep: dict, cfg: dict, feats, cut: str, n_catalog: int) -> dict:
    """The shared evaluate() + top-10 beyond-accuracy numbers for every list."""
    k = cfg["eval"]["k_rank"]
    out = {}
    for name, r in recs.items():
        print(f"\n--- {name} ---")
        res = evaluate(r, prep["targets"], prep["slice_of_item"], cfg, user_ids=prep["user_ids"])
        out[name] = {"res": res, "cutoff": prep["cutoff"],
                     "beyond": beyond_accuracy(r, cut, prep["cold_mask"], n_catalog, k=k,
                                               features_dir=feats)}
    return out


def mean_of(table: pd.DataFrame, model: str, sl: str, metric: str) -> float:
    return float(table[(table["model"] == model) & (table["slice"] == sl)][metric].iloc[0])


def compare_means(table, ref: pd.DataFrame, stage: str, tol: float, label: str) -> list:
    """Metric means of `stage` vs its row in a saved table, every slice. Prints each line and
    returns the failures."""
    mine, other = table[table["model"] == stage], ref[ref["model"] == stage]
    if other.empty:
        print(f"  {stage}: no such row in {label}: FAIL")
        return [f"{stage} missing in {label}"]
    other, bad = other.set_index("slice"), []
    print(f"  {stage} vs {label} (tolerance {tol}):")
    for _, row in mine.iterrows():
        s = row["slice"]
        if s not in other.index:
            bad.append(f"{stage} {s} missing in {label}")
            print(f"    {s}: missing in {label}: FAIL")
            continue
        for m in rb.METRICS:
            got, exp = float(row[m]), float(other.loc[s, m])
            ok = abs(got - exp) <= tol or (np.isnan(got) and np.isnan(exp))
            print(f"    {s:>20} {m:>10}: got {got:.6f}, expected {exp:.6f}, diff "
                  f"{got - exp:+.6f} {'PASS' if ok else 'FAIL'}")
            if not ok:
                bad.append(f"{stage} {s} {m} {got:.6f} vs {exp:.6f}")
    return bad


def find_report(name: str, art: Path, reports: Path) -> Path:
    for p in (reports / name, art / "results" / name):
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found in {reports} or {art / 'results'}; the rehearsal "
                            f"compares against it.")


def known_checks(table: pd.DataFrame) -> list:
    """Retriever Recall@100 vs the known validation numbers; MF+BPR with a looser tolerance."""
    bad = []
    print(f"\nRetriever Recall@100 vs the known validation numbers (tolerance {KNOWN_TOL}):")
    for model, vals in KNOWN_R100.items():
        for s, exp in zip(SLICES4, vals):
            got = mean_of(table, model, s, "Recall@100")
            ok = abs(got - exp) <= KNOWN_TOL
            print(f"  {model:>10} {s:>8}: got {got:.6f}, expected {exp:.4f}, diff "
                  f"{got - exp:+.6f} {'PASS' if ok else 'FAIL'}")
            if not ok:
                bad.append(f"{model} {s} Recall@100 {got:.6f} vs {exp}")
    print("MF+BPR Recall@100 (retrained, so not exact):")
    for s, (exp, tol) in MF_KNOWN.items():
        got = mean_of(table, "MFBPR", s, "Recall@100")
        ok = abs(got - exp) <= tol
        print(f"  MFBPR {s:>8}: got {got:.6f}, expected {exp} +/- {tol}: {'PASS' if ok else 'FAIL'}")
        if not ok:
            bad.append(f"MFBPR {s} Recall@100 {got:.6f} vs {exp} +/- {tol}")
    return bad


# ---------------------------------------------------------------------- criteria (docs/01 s.6)
def _verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def criterion_1(diff_tt_knn: pd.DataFrame, k_ret: int = 100) -> dict:
    """Two-Tower minus ContentKNN, cold Recall@100: paired CI above 0."""
    d = diff_tt_knn[(diff_tt_knn["slice"] == "cold")
                    & (diff_tt_knn["metric"] == f"Recall@{k_ret}")].iloc[0]
    return {"criterion": 1, "result": _verdict(bool(d["ci_lo"] > 0)),
            "detail": f"cold Recall@{k_ret} Two-Tower minus ContentKNN {d['mean_diff']:+.4f} "
                      f"[{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}], n={int(d['n_users'])}; "
                      f"needs CI above 0"}


def criterion_2(tt: tuple, mf: tuple, keep: float = 0.95) -> dict:
    """Two-Tower warm NDCG@10 at least keep x MF+BPR's, or the two CIs overlap.
    tt, mf: (mean, ci_lo, ci_hi)."""
    ratio_ok = tt[0] >= keep * mf[0]
    overlap = tt[1] <= mf[2] and mf[1] <= tt[2]
    ratio = f"{tt[0] / mf[0]:.1%}" if mf[0] > 0 else "n/a (MF+BPR is 0)"
    return {"criterion": 2, "result": _verdict(bool(ratio_ok or overlap)),
            "detail": f"warm NDCG@10 Two-Tower {tt[0]:.4f} [{tt[1]:.4f}, {tt[2]:.4f}] vs MF+BPR "
                      f"{mf[0]:.4f} [{mf[1]:.4f}, {mf[2]:.4f}]; ratio {ratio} (needs >= "
                      f"{keep:.0%}); CIs overlap: {'yes' if overlap else 'no'}"}


def criterion_3() -> dict:
    return {"criterion": 3, "result": "checked on Day 9",
            "detail": "p95 API latency < 50 ms on CPU: checked on Day 9, not here"}


def criterion_4(diff_b_a: pd.DataFrame, k: int) -> dict:
    """Same rule and code as run_ranker.py (rr.criterion_4)."""
    c = rr.criterion_4(diff_b_a, k, where="test")
    d = diff_b_a[diff_b_a["metric"] == f"NDCG@{k}"].set_index("slice")
    return {"criterion": 4, "result": _verdict(c["holds"]),
            "detail": f"NDCG@{k} B minus A: all {d.loc['all', 'mean_diff']:+.4f} "
                      f"[{d.loc['all', 'ci_lo']:+.4f}, {d.loc['all', 'ci_hi']:+.4f}]; cold "
                      f"{d.loc['cold', 'mean_diff']:+.4f} [{d.loc['cold', 'ci_lo']:+.4f}, "
                      f"{d.loc['cold', 'ci_hi']:+.4f}]; needs all CI above 0 and cold CI not "
                      f"below 0"}


def criterion_5(ndcg_c: float, ndcg_b: float, div_diff: tuple, keep: float = rs.KEEP) -> dict:
    """Stage C NDCG@10 at least keep x stage B's, and paired diversity change CI above 0.
    div_diff: (mean, ci_lo, ci_hi) of C minus B."""
    ok = ndcg_c >= keep * ndcg_b and div_diff[1] > 0
    return {"criterion": 5, "result": _verdict(bool(ok)),
            "detail": f"NDCG@10 C {ndcg_c:.4f} vs B {ndcg_b:.4f} ({rs._ratio(ndcg_c, ndcg_b)} of B, "
                      f"needs >= {keep:.0%}); diversity C minus B {div_diff[0]:+.4f} "
                      f"[{div_diff[1]:+.4f}, {div_diff[2]:+.4f}] (needs CI above 0)"}


# ---------------------------------------------------------------------- tables and figures
def diff_columns(table: pd.DataFrame, diffs: dict, name) -> pd.DataFrame:
    """Add paired-difference columns. diffs: {(row model, ref): compare() table}; the columns
    are name(metric, ref) + {'', '_lo', '_hi'}, filled on that model's rows (NaN elsewhere)."""
    out = table.copy()
    for ref in sorted({r for _, r in diffs}):
        for m in rb.METRICS:
            for suf, src in (("", "mean_diff"), ("_lo", "ci_lo"), ("_hi", "ci_hi")):
                vals = []
                for mod, s in zip(out["model"], out["slice"]):
                    d = diffs.get((mod, ref))
                    vals.append(np.nan if d is None else float(
                        d[(d["metric"] == m) & (d["slice"] == s)][src].iloc[0]))
                out[f"{name(m, ref)}{suf}"] = vals
    return out


def plot_slices(table: pd.DataFrame, models, metric: str, slices, path: Path, title: str):
    """Small multiples: one panel per slice, mean with 95% CI per model (single hue; the model
    names are on the axis, so identity never depends on color)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    slices = [s for s in slices if s in set(table["slice"])]
    fig, axes = plt.subplots(1, len(slices), figsize=(3.2 * len(slices), 0.5 * len(models) + 1.6),
                             sharey=True, squeeze=False)
    for ax, s in zip(axes[0], slices):
        t = table[table["slice"] == s].set_index("model").reindex(list(models))
        y = np.arange(len(models))[::-1]
        mean, lo, hi = t[metric].to_numpy(), t[f"{metric}_lo"].to_numpy(), t[f"{metric}_hi"].to_numpy()
        ax.hlines(y, lo, hi, color="#257de0", linewidth=2)
        ax.plot(mean, y, "o", color="#257de0", markersize=8, markeredgecolor="white",
                markeredgewidth=2)
        n = int(t["n_users"].max()) if t["n_users"].notna().any() else 0
        ax.set_title(f"{s} (n={n:,})", fontsize=10, color="#191919")
        ax.set_yticks(y, list(models), fontsize=9, color="#191919")
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
        ax.set_xlim(left=0)
    axes[0][len(slices) // 2].set_xlabel(f"{metric} (dot = mean, line = 95% CI)", color="#666666")
    fig.suptitle(title, color="#191919", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------- modes
def rehearse(interim: str, artifacts: str, cfg: dict | None = None, final_path=tw.FINAL_YAML,
             reports: str = "reports", commit: str | None = None, expect: bool = True) -> dict:
    """Validation run of the full pipeline; writes rehearsal_ok.json only if every check passes.
    expect=False (tests only) skips the known-number and expected-count checks; the
    comparisons with val_ranker.csv / val_rerank.csv always run."""
    art, rep = Path(artifacts), Path(reports)
    ok_p = art / "rehearsal" / "rehearsal_ok.json"
    ok_p.unlink(missing_ok=True)              # a failed or interrupted rehearsal leaves none
    commit = resolve_commit(commit)
    ref_ranker = find_report("val_ranker.csv", art, rep)
    ref_rerank = find_report("val_rerank.csv", art, rep)
    cfg = tw.load_final(final_path, cfg)
    set_seed(cfg["seed"])
    lam = float(cfg["rerank"]["mmr_lambda"])
    print(f"=== REHEARSAL on validation (commit {commit}) ===")
    print(f"frozen settings: ranker {cfg['ranker']['params']}; mmr_lambda {lam}; use_rules "
          f"{cfg['rerank']['use_rules']}; mf_fixed_epochs {cfg['final']['mf_fixed_epochs']}")
    b = build("rehearse", interim, artifacts, cfg, final_path, commit, expect)
    results = evaluate_lists(b["recs"], b["prep"], cfg, b["feats"], b["cut"], b["n_catalog"])
    table = rb.results_table(results)
    print("\n" + rb.pretty(table).to_string(index=False))
    table.to_csv(b["out"] / "rehearsal_table.csv", index=False)

    bad = known_checks(table) if expect else []
    if not expect:
        print("\nKnown-number checks switched off (test run).")
    print("\nStages vs the saved validation tables:")
    bad += compare_means(table, pd.read_csv(ref_ranker), STAGE_A, TOL_A, ref_ranker.name)
    bad += compare_means(table, pd.read_csv(ref_ranker), STAGE_B, TOL_BCD, ref_ranker.name)
    for s in (rs.stage_c(lam), rs.stage_d(lam)):
        bad += compare_means(table, pd.read_csv(ref_rerank), s, TOL_BCD, ref_rerank.name)
    if bad:
        stop(f"the rehearsal does not reproduce validation ({len(bad)} mismatches): "
             + "; ".join(bad[:20]) + ". rehearsal_ok.json was NOT written. Tell the project owner.")
    ok = {"date": now(), "commit": commit, "final_yaml_sha256": sha256(final_path)}
    ok_p.write_text(json.dumps(ok, indent=2))
    print(f"\nREHEARSAL PASS. Wrote {ok_p}.")
    return {"table": table, "results": results, "ok": ok}


def prepare(interim: str, artifacts: str, cfg: dict | None = None, final_path=tw.FINAL_YAML,
            commit: str | None = None, expect: bool = True) -> dict:
    """Build and freeze every test list. No metric, hit count or label is printed or saved."""
    art = Path(artifacts)
    if (art / "results" / "test_done.json").exists():
        stop("artifacts/results/test_done.json exists: the test was already scored, so "
             "artifacts/test/ is frozen and --prepare will not touch it.")
    commit = resolve_commit(commit)
    ok_p = art / "rehearsal" / "rehearsal_ok.json"
    if not ok_p.exists():
        stop("no passed rehearsal (artifacts/rehearsal/rehearsal_ok.json). Run --rehearse first.")
    ok = json.loads(ok_p.read_text())
    if ok.get("final_yaml_sha256") != sha256(final_path):
        stop("configs/final.yaml changed since the rehearsal. Run --rehearse again.")
    if ok.get("commit") != commit:
        stop(f"the rehearsal was run at commit {ok.get('commit')}, the code is now at {commit}. "
             f"Run --rehearse again.")
    cfg = tw.load_final(final_path, cfg)
    set_seed(cfg["seed"])
    print(f"=== PREPARE the test window: build and freeze lists, no metrics (commit {commit}) ===")
    print(f"frozen settings: ranker {cfg['ranker']['params']}; mmr_lambda "
          f"{cfg['rerank']['mmr_lambda']}; use_rules {cfg['rerank']['use_rules']}; "
          f"mf_fixed_epochs {cfg['final']['mf_fixed_epochs']}")
    b = build("test", interim, artifacts, cfg, final_path, commit, expect)
    files = sorted(p for p in b["out"].glob("recs_*.npy")) + [b["out"] / "users.json"]
    man = {"date": now(), "commit": commit, "final_yaml_sha256": sha256(final_path),
           "files": {p.name: sha256(p) for p in files}}
    (b["out"] / "manifest.json").write_text(json.dumps(man, indent=2))
    print(f"Saved {len(files)} frozen files and {b['out'] / 'manifest.json'}.")
    return {"manifest": man, "n_users": len(b["users"]), "n_cold_users": b["n_cold_users"]}


def score(interim: str, artifacts: str, cfg: dict | None = None, final_path=tw.FINAL_YAML,
          reports: str = "reports", rerun: bool = False) -> dict:
    """Score the frozen test lists once. Nothing is trained or changed."""
    art, rep = Path(artifacts), Path(reports)
    test_dir, res_dir = art / "test", art / "results"
    man_p, done_p = test_dir / "manifest.json", res_dir / "test_done.json"
    if not man_p.exists():
        stop("artifacts/test/manifest.json not found. Run --prepare first.")
    man = json.loads(man_p.read_text())
    bad = [n for n, h in man["files"].items()
           if not (test_dir / n).exists() or sha256(test_dir / n) != h]
    if man["final_yaml_sha256"] != sha256(final_path):
        bad.append("configs/final.yaml")
    if bad:
        stop(f"these files changed after --prepare: {', '.join(bad)}. The frozen lists are no "
             f"longer the ones that were prepared.")
    if done_p.exists() and not rerun:
        stop("the test was already scored (artifacts/results/test_done.json). It is run once. "
             "Pass --i-know-this-is-the-test to write a separate _rerun copy.")
    suffix = "_rerun" if done_p.exists() else ""
    score_commit = current_commit()
    cfg = tw.load_final(final_path, cfg)
    set_seed(cfg["seed"])
    k_ret, k, ev = cfg["eval"]["k_retrieval"], cfg["eval"]["k_rank"], cfg["eval"]
    lam = float(cfg["rerank"]["mmr_lambda"])
    sc, sd = rs.stage_c(lam), rs.stage_d(lam)
    print(f"=== SCORING THE TEST WINDOW{' (RERUN)' if suffix else ''} ===")
    print(f"Lists prepared at commit {man['commit']}; scored at commit {score_commit}.")

    inter, items, cutoffs, item_index, feats = rm.load_inputs(interim, artifacts)
    prep = rp.prepare_window(inter, items, item_index, cutoffs, "test", cfg, cut_name="T2")
    del inter
    if json.loads((test_dir / "users.json").read_text()) != list(prep["user_ids"]):
        stop("the test users differ from the frozen user list.")
    n_catalog = len(split.eligible_catalog(items, cutoffs, CATALOG_WINDOW["T2"]))
    names = list(RETRIEVERS) + [STAGE_A, STAGE_B, sc, sd]
    recs = {n: np.load(test_dir / f"recs_{n}.npy") for n in names}
    results = evaluate_lists(recs, prep, cfg, feats, "T2", n_catalog)
    table = rb.results_table(results)
    print("\n" + rb.pretty(table).to_string(index=False))
    n_cold = int(table[(table["model"] == "TwoTower") & (table["slice"] == "cold")]["n_users"].iloc[0])
    if n_cold < 1000:
        print(f"WARNING: only {n_cold:,} users have a cold target: cold numbers are UNSTABLE.")

    def show(a, b, d):
        print(f"\n=== Paired difference, {a} minus {b} (mean_diff [95% CI]) ===")
        print("\n".join(f"  {r.slice:>20} {r.metric:>10}: {r.mean_diff:+.4f} "
                        f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] n={r.n_users:,}"
                        for r in d.itertuples()))
        return d

    # 1. Retrievers.
    ret_diffs = {(m, "TwoTower"): show("TwoTower", m, compare(results["TwoTower"]["res"],
                                                              results[m]["res"]))
                 for m in RETRIEVERS if m != "TwoTower"}
    ret = diff_columns(table[table["model"].isin(RETRIEVERS)], ret_diffs,
                       lambda m, ref: f"{m}_TwoTower_minus_this")
    ret[f"cold_share_top{k_ret}"] = [cold_share(recs[m], prep["cold_mask"], k_ret)
                                     if s == "all" else np.nan
                                     for m, s in zip(ret["model"], ret["slice"])]
    print(f"\nCold share of the top {k_ret}: " + ", ".join(
        f"{m} {cold_share(recs[m], prep['cold_mask'], k_ret):.4f}" for m in RETRIEVERS))

    # 2. Stages.
    pairs = {(STAGE_B, "A"): STAGE_A, (sc, "B"): STAGE_B, (sd, "C"): sc, (sc, "A"): STAGE_A}
    st_diffs = {key: show(key[0], ref, compare(results[key[0]]["res"], results[ref]["res"]))
                for key, ref in pairs.items()}
    stg = diff_columns(table[table["model"].isin([STAGE_A, STAGE_B, sc, sd])], st_diffs,
                       lambda m, ref: f"{m}_diff_vs_{ref}")
    content = rr.load_content(feats, "T2")
    div = {s: rs.per_user_diversity(recs[s], content, k) for s in (STAGE_B, sc)}
    div_cb = paired_bootstrap_diff(div[sc], div[STAGE_B], ev["bootstrap_samples"], ev["ci_level"],
                                   cfg["seed"])
    print(f"\nPer-user top-{k} diversity, {sc} minus {STAGE_B}: {div_cb[0]:+.4f} "
          f"[{div_cb[1]:+.4f}, {div_cb[2]:+.4f}]")
    for j, suf in enumerate(("", "_lo", "_hi")):
        stg[f"diversity_diff_vs_B{suf}"] = [div_cb[j] if (m == sc and s == "all") else np.nan
                                            for m, s in zip(stg["model"], stg["slice"])]
    for key in rs.BEYOND:
        stg[key] = [results[m]["beyond"][key] if s == "all" else np.nan
                    for m, s in zip(stg["model"], stg["slice"])]
    print(f"\n=== Top-{k} beyond accuracy ===")
    print(pd.DataFrame({m: results[m]["beyond"] for m in (STAGE_A, STAGE_B, sc, sd)}).T
          .to_string(float_format=lambda x: f"{x:.5f}"))

    # 3. Success criteria.
    def triple(model, sl, metric):
        t = table[(table["model"] == model) & (table["slice"] == sl)].iloc[0]
        return (float(t[metric]), float(t[f"{metric}_lo"]), float(t[f"{metric}_hi"]))

    crit = [criterion_1(ret_diffs[("ContentKNN", "TwoTower")], k_ret),
            criterion_2(triple("TwoTower", "warm", f"NDCG@{k}"),
                        triple("MFBPR", "warm", f"NDCG@{k}")),
            criterion_3(),
            criterion_4(st_diffs[(STAGE_B, "A")], k),
            criterion_5(mean_of(table, sc, "all", f"NDCG@{k}"),
                        mean_of(table, STAGE_B, "all", f"NDCG@{k}"), div_cb)]
    crit_df = pd.DataFrame(crit)
    print("\n=== Success criteria (docs/01 section 6), reported as they are ===")
    for c in crit:
        print(f"  Criterion {c['criterion']}: {c['result']}. {c['detail']}")

    # Save, copy to Drive, then mark the test as done.
    paths = {}
    for name in OUTPUTS:
        stem, ext = name.rsplit(".", 1)
        paths[name] = rep / f"{stem}{suffix}.{ext}"
        paths[name].parent.mkdir(parents=True, exist_ok=True)
    ret.to_csv(paths["test_retrieval.csv"], index=False)
    stg.to_csv(paths["test_stages.csv"], index=False)
    crit_df.to_csv(paths["test_criteria.csv"], index=False)
    plot_slices(table, RETRIEVERS, f"Recall@{k_ret}", rp.SLICE_ORDER,
                paths["figures/test_retrieval.png"], f"Test window: Recall@{k_ret} per slice")
    plot_slices(table, [STAGE_A, STAGE_B, sc, sd], f"NDCG@{k}", rp.SLICE_ORDER,
                paths["figures/test_stages.png"], f"Test window: NDCG@{k} per stage")
    res_dir.mkdir(parents=True, exist_ok=True)
    for p in paths.values():
        shutil.copy2(p, res_dir / p.name)
        print(f"Saved {p} and {res_dir / p.name}")
    run_date = now()
    done = {"date": run_date, "prepare_commit": man["commit"], "score_commit": score_commit,
            "final_yaml_sha256": man["final_yaml_sha256"], "frozen_files": man["files"],
            "outputs": {p.name: sha256(p) for p in paths.values()}, "rerun": bool(suffix)}
    done_out = res_dir / f"test_done{suffix}.json"
    done_out.write_text(json.dumps(done, indent=2))
    print(f"Wrote {done_out}.")
    block = notes_block(run_date, man["commit"], score_commit, table, crit, div_cb, sc, k_ret, k,
                        bool(suffix))
    print("\n--- paste into reports/notes.md ---\n" + block)
    return {"retrieval": ret, "stages": stg, "criteria": crit_df, "table": table,
            "done": done, "notes": block, "paths": paths}


def notes_block(date, prep_commit, score_commit, table, crit, div_cb, sc, k_ret, k, rerun) -> str:
    def row(model):
        return " / ".join(f"{mean_of(table, model, s, f'Recall@{k_ret}'):.4f}" for s in SLICES4)
    n = {s: int(table[(table["model"] == "TwoTower") & (table["slice"] == s)]["n_users"].iloc[0])
         for s in SLICES4}
    lines = [f"## Day 8b: TEST results{' (RERUN)' if rerun else ''} ({date[:10]})",
             (f"- Run {date}; lists prepared at commit {prep_commit[:12]}, scored at "
              f"{score_commit[:12]}. Users: all {n['all']:,}, cold {n['cold']:,}, long-tail "
              f"{n['longtail']:,}, warm {n['warm']:,}."),
             f"- Recall@{k_ret} all / cold / long-tail / warm: " + "; ".join(
                 f"{m} {row(m)}" for m in RETRIEVERS) + ".",
             f"- NDCG@{k} all: " + ", ".join(
                 f"{s} {mean_of(table, s, 'all', f'NDCG@{k}'):.4f}"
                 for s in table["model"].unique() if s not in RETRIEVERS)
             + f". Diversity C minus B {div_cb[0]:+.4f} [{div_cb[1]:+.4f}, {div_cb[2]:+.4f}].",
             "- Criteria: " + "; ".join(f"{c['criterion']} {c['result']}" for c in crit) + "."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- CLI
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Day 8b final test: --rehearse, --prepare, --score.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rehearse", action="store_true", help="validation run; can be repeated")
    g.add_argument("--prepare", action="store_true", help="build and freeze the test lists")
    g.add_argument("--score", action="store_true", help="score the frozen test lists ONCE")
    ap.add_argument("--i-know-this-is-the-test", dest="rerun", action="store_true",
                    help="score again into separate _rerun files")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    if a.rehearse:
        rehearse(a.interim, a.artifacts)
    elif a.prepare:
        prepare(a.interim, a.artifacts)
    else:
        score(a.interim, a.artifacts, rerun=a.rerun)
