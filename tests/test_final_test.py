"""Day 8b: scripts/final_test.py on toy data (CPU, tiny models, bootstrap 50).

One toy world is built per module: interactions in every window (also after T2), item features
for T0/T1/T2, the Day 6a/6b Two-Tower checkpoints and candidates (train_windows.run), the Day 7b
ranker run (val_ranker.csv) and the Day 8a rerank run (val_rerank.csv). Each test works on its
own copy. One test user ("v00") has earlier likes only on an item WITHOUT metadata, so the models
have no history for them and they get no candidates (a row of -1).
"""
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from novarec.config import ROOT, _merge, load_config
from novarec.models.mf_bpr import MFBPR
from novarec.models.two_tower import TwoTower

SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location("final_test", SCRIPTS / "final_test.py")
ft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft)

CUT = {"window_start": 0, "T0": 100, "T1": 200, "T2": 300, "window_end": 400}
RUN = "run"
N_ITEMS, N_USERS = 30, 40
FINAL = {"models": {"two_tower": {"lr": 0.01, "weight_decay": 1.0, "tau": 0.05,
                                  "id_dropout": 0.3}},
         "ranker": {"params": {"max_depth": 3, "learning_rate": 0.1, "n_estimators": 20,
                               "subsample": 0.8, "colsample_bytree": 0.8}},
         "rerank": {"mmr_lambda": 0.85, "use_rules": False},
         "final": {"fixed_epochs": 2, "t1_checkpoint": f"tuning/{RUN}/two_tower_T1.pt",
                   "mf_fixed_epochs": 2}}
NO_CAND_USER = "v00"
METRIC_WORDS = re.compile(r"\b(recall|ndcg|hits?|precision|mrr|auc|map)\b", re.IGNORECASE)
DECIMAL = re.compile(r"\d+\.\d+")


def base_cfg():
    c = load_config()
    c["eval"] = dict(c["eval"], bootstrap_samples=50)
    c["models"] = dict(c["models"])
    c["models"]["two_tower"] = dict(c["models"]["two_tower"], dim=8, hidden=16, batch_size=4)
    c["models"]["mf_bpr"] = dict(c["models"]["mf_bpr"], dim=8, batch_size=16)
    return c


# ---------------------------------------------------------------------- toy world
def toy_events(seed=0):
    """40 users: 3 likes before T0, events in [T0,T1), [T1,T2) and after T2. Items 27-29 first
    appear after T2 (cold in the test window). Plus user v00 (see module docstring)."""
    rng = np.random.default_rng(seed)
    first = {f"i{j:02d}": (5 if j < 18 else 150 if j < 23 else 250 if j < 27 else 350)
             for j in range(N_ITEMS)}
    rows = []
    for u in range(N_USERS):
        uid = f"u{u:02d}"
        old = rng.choice(18, size=3, replace=False)
        rows += [(uid, f"i{j:02d}", int(rng.integers(1, 100)), 1) for j in old]
        rest = [j for j in rng.permutation(N_ITEMS) if j not in old]
        for lo, hi in ((100, 200), (200, 300), (300, 400)):
            for j in [j for j in rest if first[f"i{j:02d}"] < hi][:2]:
                rest.remove(j)
                rows.append((uid, f"i{j:02d}", int(rng.integers(max(first[f"i{j:02d}"], lo), hi)),
                             int(rng.random() < 0.7)))
    rows += [(NO_CAND_USER, "x00", 50, 1), (NO_CAND_USER, "i01", 350, 1)]
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "label"])
    cats = [[] if j in (3, 20) else ["Sports & Outdoors", f"C{j % 3}", f"L{j % 5}"]
            for j in range(N_ITEMS)]
    items = pd.DataFrame({"item_id": list(first) + ["x00"],
                          "first_ts": list(first.values()) + [5],
                          "has_meta": [True] * N_ITEMS + [False], "categories": cats + [[]]})
    return inter, items


def write_data(root: Path, inter, items):
    interim, art = root / "interim", root / "artifacts"
    interim.mkdir(parents=True, exist_ok=True)
    (art / "features").mkdir(parents=True, exist_ok=True)
    inter.to_parquet(interim / "interactions.parquet")
    items.to_parquet(interim / "items.parquet")
    meta = sorted(items.loc[items["has_meta"], "item_id"])           # like the real index
    index = {i: n for n, i in enumerate(meta)}
    (art / "cutoffs.json").write_text(json.dumps(CUT))
    (art / "features" / "item_index.json").write_text(json.dumps(index))
    for k, w in enumerate(("T0", "T1", "T2")):
        d = art / "features" / w
        d.mkdir(exist_ok=True)
        v = np.random.default_rng(10 + k).normal(size=(len(index), 6)).astype("float32")
        np.save(d / "content.npy", v / np.linalg.norm(v, axis=1, keepdims=True))
        np.savez(d / "categories.npz", leaf=np.arange(len(index)) % 4, top=np.ones(len(index)))


def build_world(root: Path):
    cfg = base_cfg()
    inter, items = toy_events()
    write_data(root, inter, items)
    interim, art, rep = root / "interim", root / "artifacts", root / "reports"
    final = root / "final.yaml"
    final.write_text(yaml.safe_dump(FINAL))
    merged = _merge(cfg, FINAL)
    data = ft.rm.load_inputs(str(interim), str(art))
    TwoTower().fit(data[0], data[1], cutoffs=data[2], window="T1", item_index=data[3],
                   params=dict(merged["models"]["two_tower"], epochs=2), seed=cfg["seed"],
                   ckpt_dir=str(art / "tuning" / RUN), features_dir=data[4], verbose=False)
    ft.tw.run(str(interim), str(art), dict(cfg), final_path=final, tuning_csv=None,
              out_csv=str(root / "candidate_report.csv"))
    ft.rr.run(str(interim), str(art), dict(cfg), final_path=final, tuning_csv=None,
              expect_t0=None, reports=str(rep))
    with pytest.MonkeyPatch.context() as mp:     # the real run chose 0.85; force it on toy data
        mp.setattr(ft.rs, "choose_lambda", lambda rows, ndcg_b, keep=ft.rs.KEEP: (
            0.85, [dict(r, qualifies=r["lam"] == 0.85) for r in rows]))
        ft.rs.run(str(interim), str(art), dict(cfg), final_path=final, reports=str(rep))
    (art / "mf.pt").write_bytes(b"day4 mf")
    (art / "ablation").mkdir()
    (art / "ablation" / "keep.pt").write_bytes(b"abl")


def args(root: Path):
    return str(root / "interim"), str(root / "artifacts")


def rehearse(root, commit="toyA"):
    return ft.rehearse(*args(root), base_cfg(), final_path=root / "final.yaml",
                       reports=str(root / "reports"), commit=commit, expect=False)


def prepare(root, commit="toyA"):
    return ft.prepare(*args(root), base_cfg(), final_path=root / "final.yaml", commit=commit,
                      expect=False)


def score(root, rerun=False):
    return ft.score(*args(root), base_cfg(), final_path=root / "final.yaml",
                    reports=str(root / "reports"), rerun=rerun)


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    """Three snapshots: base (Day 6b-8a done), rehearsed, prepared."""
    base = tmp_path_factory.mktemp("base")
    build_world(base)
    rehearsed = tmp_path_factory.mktemp("rehearsed")
    shutil.copytree(base, rehearsed, dirs_exist_ok=True)
    rehearse(rehearsed)
    prepared = tmp_path_factory.mktemp("prepared")
    shutil.copytree(rehearsed, prepared, dirs_exist_ok=True)
    prepare(prepared)
    return {"base": base, "rehearsed": rehearsed, "prepared": prepared}


def copy_of(worlds, name, tmp_path) -> Path:
    root = tmp_path / name
    shutil.copytree(worlds[name], root)
    return root


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def protected(root: Path) -> dict:
    art = root / "artifacts"
    files = [art / "mf.pt", art / "ranked_T1.parquet", art / "candidates_T0.parquet",
             art / "candidates_T1.parquet", root / "final.yaml", ROOT / "configs" / "final.yaml"]
    files += sorted(art.glob("ranker_val*.json")) + sorted((art / "final").glob("two_tower_T*.pt"))
    files += sorted(p for d in ("tuning", "ablation") for p in (art / d).rglob("*") if p.is_file())
    return {str(p): md5(p) for p in files}


def folder_hashes(d: Path) -> dict:
    return {str(p.relative_to(d)): md5(p) for p in sorted(d.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------- full flow
def test_full_flow_writes_every_output_and_keeps_protected_files(worlds, tmp_path, capsys):
    root = copy_of(worlds, "base", tmp_path)
    before = protected(root)
    rehearse(root)
    text = capsys.readouterr().out
    ok = json.loads((root / "artifacts" / "rehearsal" / "rehearsal_ok.json").read_text())
    assert ok["commit"] == "toyA" and ok["final_yaml_sha256"] == ft.sha256(root / "final.yaml")
    assert "REHEARSAL PASS" in text and "FAIL" not in text
    for s in ("A_two_tower", "B_ranker", "C_mmr_0.85", "D_mmr_0.85_rules"):
        assert f"{s} vs val_" in text
    assert (root / "artifacts" / "mf.pt").read_bytes() == b"day4 mf"

    prepare(root)
    man = json.loads((root / "artifacts" / "test" / "manifest.json").read_text())
    assert {f"recs_{n}.npy" for n in ("Popularity", "ContentKNN", "MFBPR", "TwoTower",
                                      "A_two_tower", "B_ranker", "C_mmr_0.85",
                                      "D_mmr_0.85_rules")} | {"users.json"} == set(man["files"])

    out = score(root)
    text = capsys.readouterr().out
    rep, res = root / "reports", root / "artifacts" / "results"
    for name in ft.OUTPUTS:
        assert (rep / name).exists() and (res / Path(name).name).exists()
    done = json.loads((res / "test_done.json").read_text())
    assert done["prepare_commit"] == "toyA" and done["score_commit"] and not done["rerun"]
    assert set(done["outputs"]) == {Path(n).name for n in ft.OUTPUTS}

    ret, stg = pd.read_csv(rep / "test_retrieval.csv"), pd.read_csv(rep / "test_stages.csv")
    crit = pd.read_csv(rep / "test_criteria.csv")
    assert set(ret["model"]) == set(ft.RETRIEVERS)
    assert {"Recall@100", "Recall@10_lo", "NDCG@10_hi", "n_users", "cold_share_top100",
            "Recall@100_TwoTower_minus_this_lo"} <= set(ret.columns)
    assert ret.loc[ret["model"] == "TwoTower", "NDCG@10_TwoTower_minus_this"].isna().all()
    assert set(stg["model"]) == {"A_two_tower", "B_ranker", "C_mmr_0.85", "D_mmr_0.85_rules"}
    for col in ("NDCG@10_diff_vs_A", "NDCG@10_diff_vs_B", "NDCG@10_diff_vs_C",
                "diversity_diff_vs_B_lo", "diversity", "distinct_leaf", "cold_share", "coverage"):
        assert col in stg.columns
    assert list(crit["criterion"]) == [1, 2, 3, 4, 5]
    assert set(crit["result"]) <= {"PASS", "FAIL", "checked on Day 9"}
    assert crit.loc[crit["criterion"] == 3, "result"].item() == "checked on Day 9"
    assert "paste into reports/notes.md" in text and out["notes"].startswith("## Day 8b")
    assert protected(root) == before


def test_user_without_candidates_stays_as_an_empty_row(worlds, tmp_path):
    root = copy_of(worlds, "prepared", tmp_path)
    test = root / "artifacts" / "test"
    users = json.loads((test / "users.json").read_text())
    assert NO_CAND_USER in users                    # the split keeps them (liked x00 before T2)
    row = users.index(NO_CAND_USER)
    for name in ("MFBPR", "TwoTower", "ContentKNN", "A_two_tower", "B_ranker", "C_mmr_0.85",
                 "D_mmr_0.85_rules"):
        r = np.load(test / f"recs_{name}.npy")
        assert len(r) == len(users) and (r[row] == -1).all(), name
    assert (np.load(test / "recs_Popularity.npy")[row] >= 0).any()  # no vector needed
    assert NO_CAND_USER not in set(pd.read_parquet(test / "candidates_T2.parquet")["user_id"])
    out = score(root)
    t = out["table"]
    assert t.loc[(t["model"] == "TwoTower") & (t["slice"] == "all"), "n_users"].item() == len(users)


# ---------------------------------------------------------------------- refusals
def test_prepare_refuses_without_rehearsal(worlds, tmp_path):
    root = copy_of(worlds, "base", tmp_path)
    with pytest.raises(SystemExit, match="no passed rehearsal"):
        prepare(root)


def test_prepare_refuses_after_final_yaml_change(worlds, tmp_path):
    root = copy_of(worlds, "rehearsed", tmp_path)
    with open(root / "final.yaml", "a") as f:
        f.write("# edited\n")
    with pytest.raises(SystemExit, match="final.yaml changed"):
        prepare(root)


def test_prepare_refuses_after_commit_change(worlds, tmp_path):
    root = copy_of(worlds, "rehearsed", tmp_path)
    with pytest.raises(SystemExit, match="run --rehearse again|Run --rehearse again"):
        prepare(root, commit="toyB")


def test_prepare_refuses_after_test_done_and_never_touches_test_folder(worlds, tmp_path):
    root = copy_of(worlds, "prepared", tmp_path)
    score(root)
    before = folder_hashes(root / "artifacts" / "test")
    with pytest.raises(SystemExit, match="already scored"):
        prepare(root)
    assert folder_hashes(root / "artifacts" / "test") == before


def test_failed_rehearsal_removes_old_ok_file(worlds, tmp_path):
    root = copy_of(worlds, "rehearsed", tmp_path)
    ref = root / "reports" / "val_ranker.csv"
    df = pd.read_csv(ref)
    df.loc[df["model"] == "A_two_tower", "NDCG@10"] += 0.01
    df.to_csv(ref, index=False)
    with pytest.raises(SystemExit, match="does not reproduce validation"):
        rehearse(root)
    assert not (root / "artifacts" / "rehearsal" / "rehearsal_ok.json").exists()


def test_rehearsal_stops_when_too_many_old_candidates_differ(worlds, tmp_path):
    root = copy_of(worlds, "base", tmp_path)
    p = root / "artifacts" / "candidates_T1.parquet"
    c = pd.read_parquet(p)
    u = c["user_id"].iloc[0]                       # 1 of ~40 users = more than 1%
    mine = c.index[c["user_id"] == u]
    c.loc[mine[-1], "item_id"] = "i29" if c.loc[mine[-1], "item_id"] != "i29" else "i28"
    c.drop_duplicates(["user_id", "item_id"]).to_parquet(p)
    with pytest.raises(SystemExit, match="do not match the candidate file"):
        rehearse(root)


def test_score_refuses_without_manifest(worlds, tmp_path):
    root = copy_of(worlds, "rehearsed", tmp_path)
    with pytest.raises(SystemExit, match="manifest.json not found"):
        score(root)


def test_score_refuses_after_a_list_changes(worlds, tmp_path):
    root = copy_of(worlds, "prepared", tmp_path)
    p = root / "artifacts" / "test" / "recs_TwoTower.npy"
    r = np.load(p)
    r[0, :2] = r[0, [1, 0]]
    np.save(p, r)
    with pytest.raises(SystemExit, match="recs_TwoTower.npy"):
        score(root)


def test_score_once_then_refuses_and_rerun_writes_separate_files(worlds, tmp_path):
    root = copy_of(worlds, "prepared", tmp_path)
    score(root)
    res, rep = root / "artifacts" / "results", root / "reports"
    first = {**folder_hashes(res), **{f"rep/{k}": v for k, v in folder_hashes(rep).items()}}
    with pytest.raises(SystemExit, match="already scored"):
        score(root)
    score(root, rerun=True)
    for name in ft.OUTPUTS:
        stem, ext = name.rsplit(".", 1)
        assert (rep / f"{stem}_rerun.{ext}").exists()
        assert (res / f"{Path(stem).name}_rerun.{ext}").exists()
    assert json.loads((res / "test_done_rerun.json").read_text())["rerun"] is True
    after = {**folder_hashes(res), **{f"rep/{k}": v for k, v in folder_hashes(rep).items()}}
    assert {k: after[k] for k in first} == first          # first results untouched


def test_score_after_a_crash_can_start_again(worlds, tmp_path, monkeypatch):
    root = copy_of(worlds, "prepared", tmp_path)
    monkeypatch.setattr(ft, "plot_slices", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    with pytest.raises(OSError):
        score(root)
    assert not (root / "artifacts" / "results" / "test_done.json").exists()
    monkeypatch.undo()
    score(root)
    assert (root / "artifacts" / "results" / "test_done.json").exists()


# ---------------------------------------------------------------------- no metrics in prepare
def test_prepare_output_has_no_metric_names_or_numbers(worlds, tmp_path, capsys):
    root = copy_of(worlds, "rehearsed", tmp_path)
    capsys.readouterr()
    prepare(root)
    text = capsys.readouterr().out
    assert "frozen settings:" in text
    kept = [line for line in text.splitlines() if not line.startswith("frozen settings:")]
    text = "\n".join(kept)
    for s in sorted(("A_two_tower", "B_ranker", ft.rs.stage_c(0.85), ft.rs.stage_d(0.85)),
                    key=len, reverse=True):
        text = text.replace(s, "")
    assert not METRIC_WORDS.search(text), METRIC_WORDS.search(text)
    assert not DECIMAL.search(text), DECIMAL.search(text)
    assert "Users with no candidates: 1" in text


# ---------------------------------------------------------------------- leakage
def snapshot(test: Path) -> dict:
    out = {p.name: md5(p) for p in sorted(test.glob("recs_*.npy"))}
    out["users"] = md5(test / "users.json")
    out["ranker"] = md5(test / "ranker.json")
    out["candidates"] = pd.read_parquet(test / "candidates_T2.parquet")
    out["ranked"] = pd.read_parquet(test / "ranked.parquet")
    out["mf"] = torch.load(test / "mf.pt", weights_only=False)["model"]
    return out


def test_events_at_or_after_t2_do_not_change_any_test_model_or_list(worlds, tmp_path, capsys):
    root = copy_of(worlds, "prepared", tmp_path)
    a = snapshot(root / "artifacts" / "test")
    p = root / "interim" / "interactions.parquet"
    inter = pd.read_parquet(p)
    old, new = inter[inter["ts"] < 300], inter[inter["ts"] >= 300]
    users = json.loads((root / "artifacts" / "test" / "users.json").read_text())
    meta = set(pd.read_parquet(root / "interim" / "items.parquet").query("has_meta")["item_id"])
    keep = (new[(new["label"] == 1) & new["item_id"].isin(meta) & new["user_id"].isin(users)]
            .groupby("user_id").head(1).assign(ts=399))          # one target each, moved
    rng = np.random.default_rng(5)
    noise = pd.DataFrame({"user_id": rng.choice(sorted(inter["user_id"].unique()), 30),
                          "item_id": rng.choice(sorted(meta), 30), "ts": 360, "label": 0})
    pd.concat([old, keep, noise], ignore_index=True).to_parquet(p)
    capsys.readouterr()
    prepare(root)                                   # the data changed, so everything is rebuilt
    text = capsys.readouterr().out
    assert "reusing" not in text and "building ranker" in text and "MF+BPR: training" in text
    b = snapshot(root / "artifacts" / "test")
    for key in a:
        if key == "mf":
            assert all(torch.equal(a[key][t], b[key][t]) for t in a[key])
        elif isinstance(a[key], pd.DataFrame):
            pd.testing.assert_frame_equal(a[key], b[key])
        else:
            assert a[key] == b[key], key


# ---------------------------------------------------------------------- code version
def test_changed_commit_rebuilds_pieces_and_same_commit_reuses(worlds, tmp_path, capsys):
    root = copy_of(worlds, "prepared", tmp_path)
    test = root / "artifacts" / "test"
    prepare(root)                                   # same commit: everything reused
    text = capsys.readouterr().out
    assert "reusing ranker" in text and "MF+BPR: reusing" in text and "building" not in text
    rehearse(root, commit="toyB")
    prepare(root, commit="toyB")
    text = capsys.readouterr().out
    assert "building ranker" in text and "MF+BPR: training" in text
    for p in [test / "ranker.json", test / "ranked.parquet", test / "candidates_T2.parquet",
              *test.glob("recs_*.npy")]:
        assert json.loads(ft._meta(p).read_text())["commit"] == "toyB", p
    assert json.loads((test / "mf_settings.json").read_text())["commit"] == "toyB"
    assert json.loads((test / "manifest.json").read_text())["commit"] == "toyB"


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                   check=True, capture_output=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_dirty_check_only_looks_at_src_scripts_configs(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "artifacts").mkdir()
    (repo / "src" / "a.py").write_text("x = 1\n")
    (repo / "artifacts" / ".gitkeep").write_text("")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    (repo / "artifacts" / ".gitkeep").unlink()      # like the Drive symlink on Colab
    commit, dirty = ft.git_state(repo)
    assert len(commit) == 40 and not dirty
    assert ft.resolve_commit(None, repo) == commit
    (repo / "src" / "a.py").write_text("x = 2\n")
    assert ft.git_state(repo)[1]
    with pytest.raises(SystemExit, match="uncommitted changes"):
        ft.resolve_commit(None, repo)
    assert ft.resolve_commit("toy", repo) == "toy"   # tests pass the commit in


# ---------------------------------------------------------------------- MF+BPR
def mf_inputs(worlds):
    root = worlds["base"]
    data = ft.rm.load_inputs(*args(root))
    cfg = _merge(base_cfg(), dict(FINAL, final=dict(FINAL["final"], mf_fixed_epochs=3)))
    return data, cfg


def test_mf_runs_exactly_fixed_epochs_and_resume_gives_same_weights(worlds, tmp_path,
                                                                    monkeypatch, capsys):
    (inter, items, cutoffs, index, _), cfg = mf_inputs(worlds)
    a = ft.train_mf(inter, items, cutoffs, "T2", index, cfg, tmp_path / "a", "fp", "c",
                    verbose=False)
    assert len(a.history) == 3 and a.best_epoch == 2          # last epoch kept, no early stop

    real = MFBPR._epoch

    def crash(self, epoch):
        if epoch == 1:
            raise RuntimeError("session lost")
        return real(self, epoch)

    monkeypatch.setattr(MFBPR, "_epoch", crash)
    with pytest.raises(RuntimeError):
        ft.train_mf(inter, items, cutoffs, "T2", index, cfg, tmp_path / "b", "fp", "c",
                    verbose=False)
    monkeypatch.setattr(MFBPR, "_epoch", real)
    capsys.readouterr()
    b = ft.train_mf(inter, items, cutoffs, "T2", index, cfg, tmp_path / "b", "fp", "c",
                    verbose=False)
    assert "resuming after epoch 1" in capsys.readouterr().out
    assert len(b.history) == 3
    for t in a.model.state_dict():
        assert torch.equal(a.model.state_dict()[t], b.model.state_dict()[t])
    # A different fingerprint (other commit or settings) never resumes: it starts fresh.
    ft.train_mf(inter, items, cutoffs, "T2", index, cfg, tmp_path / "b", "fp2", "c2",
                verbose=False)
    assert "training 3 epochs" in capsys.readouterr().out


# ---------------------------------------------------------------------- helpers, empty rows
def test_check_candidates_tolerance_and_empty_rows(capsys):
    rng = np.random.default_rng(0)
    tt = np.stack([rng.permutation(50)[:10] for _ in range(200)])
    tt[3] = -1                                               # a user without candidates
    cand = tt[:, ::-1].copy()                                # same sets, other order
    assert ft.check_candidates(tt, cand, 0.0) == 0
    cand[0, 0] = 99
    assert ft.check_candidates(tt, cand, 0.01) == 1          # 1 of 200 <= 2 allowed
    with pytest.raises(SystemExit):
        ft.check_candidates(tt, cand, 0.0)                    # prepare: exact
    cand[1, 0] = cand[2, 0] = 99
    with pytest.raises(SystemExit):
        ft.check_candidates(tt, cand, 0.01)                   # 3 of 200 > 1%


def test_make_stages_keeps_a_user_without_candidates_as_minus_one():
    cfg = _merge(base_cfg(), FINAL)
    index = {f"i{j}": j for j in range(12)}
    rows = [("a", f"i{j}", r + 1, float(12 - r), 12 - r) for r, j in enumerate(range(12))]
    ranked = pd.DataFrame(rows, columns=["user_id", "item_id", "tt_rank", "ranker_score",
                                         "ranker_rank"])
    ranked["ranker_rank"] = ranked["ranker_rank"].rank(ascending=True).astype(int)
    ranked = ranked.sort_values("ranker_rank")
    content = np.random.default_rng(1).normal(size=(12, 4)).astype("float32")
    stages = ft.make_stages(ranked, ["a", "b"], index, content, np.arange(12) % 3 + 1,
                            np.zeros(12, dtype=bool), cfg)
    ft.check_stage_items(stages)
    for name, r in stages.items():
        assert (r[1] == -1).all(), name
        assert sorted(r[0][r[0] >= 0]) == list(range(12)), name
    assert ft.same_item_sets(stages["A_two_tower"], stages["B_ranker"]).all()


# ---------------------------------------------------------------------- criteria
def diff_table(rows):
    return pd.DataFrame(rows, columns=["slice", "metric", "n_users", "mean_diff", "ci_lo",
                                       "ci_hi"])


def test_criterion_1():
    ok = diff_table([("cold", "Recall@100", 50, 0.02, 0.01, 0.03)])
    bad = diff_table([("cold", "Recall@100", 50, 0.02, -0.001, 0.03)])
    assert ft.criterion_1(ok)["result"] == "PASS"
    assert ft.criterion_1(bad)["result"] == "FAIL"


def test_criterion_2():
    assert ft.criterion_2((0.096, 0.09, 0.10), (0.10, 0.099, 0.101))["result"] == "PASS"  # 96%
    assert ft.criterion_2((0.05, 0.04, 0.12), (0.10, 0.09, 0.11))["result"] == "PASS"   # overlap
    assert ft.criterion_2((0.05, 0.04, 0.06), (0.10, 0.09, 0.11))["result"] == "FAIL"
    assert ft.criterion_2((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))["result"] == "PASS"


def test_criterion_3():
    assert ft.criterion_3()["result"] == "checked on Day 9"


def test_criterion_4():
    def t(all_lo, cold_hi):
        return diff_table([("all", "NDCG@10", 9, 0.001, all_lo, 0.002),
                           ("cold", "NDCG@10", 9, 0.0, -0.01, cold_hi)])
    assert ft.criterion_4(t(0.0005, 0.01), 10)["result"] == "PASS"
    assert ft.criterion_4(t(-0.0001, 0.01), 10)["result"] == "FAIL"   # overall not up
    assert ft.criterion_4(t(0.0005, -0.001), 10)["result"] == "FAIL"  # cold clearly drops


def test_criterion_5():
    assert ft.criterion_5(0.0099, 0.01, (0.05, 0.04, 0.06))["result"] == "PASS"
    assert ft.criterion_5(0.0097, 0.01, (0.05, 0.04, 0.06))["result"] == "FAIL"   # 97% < 98%
    assert ft.criterion_5(0.0100, 0.01, (0.01, -0.001, 0.02))["result"] == "FAIL"  # CI not > 0


def test_checks_cannot_be_switched_off_from_the_command_line():
    opts = {o for a in ft.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--rehearse", "--prepare", "--score",
                    "--i-know-this-is-the-test", "--interim", "--artifacts"}
