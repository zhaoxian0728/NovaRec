import importlib.util
import json
import shutil
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from novarec.config import ROOT
from novarec.serve.api import app
from tests.serving import test_serving as ts


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


# ---------------------------------------------------------------------- toy serving folder
# the toy folder (tests/serving/test_serving.py), copied so this file can change parity/titles.
toy = ts.toy
ENDPOINTS = ("/info", "/demo_users", "/history", "/recommend", "/similar")


def _copy(toy, dst, users):
    shutil.copytree(toy["out"], dst)
    (dst / "parity.json").write_text(json.dumps({"seed": 0, "k": 10, "users": users,
                                                 "top10": []}))
    return dst


@pytest.fixture(scope="module")
def api(toy, tmp_path_factory):
    d = _copy(toy, tmp_path_factory.mktemp("api") / "serving", toy["user_ids"][:8])
    mp = pytest.MonkeyPatch()
    mp.setenv("NOVAREC_SERVING_DIR", str(d))
    with TestClient(app) as c:
        yield c
    mp.undo()


def _user(toy):
    return toy["user_ids"][0]


# ---------------------------------------------------------------------- /info, /demo_users
def test_info(api, toy):
    r = api.get("/info")
    assert r.status_code == 200
    j = r.json()
    assert j["loaded"] is True and j["message"] is None
    assert j["catalog_size"] == ts.N_ITEMS - 1                        # one item not in catalog
    assert j["n_users"] == len(toy["user_ids"])
    assert j["t2_unix"] == ts.T2 and j["t2_date"].startswith("1970-01-01T00:16:40")
    assert j["mmr_lambda"] == 0.85 and j["use_rules"] is False


def test_demo_users(api, toy):
    assert api.get("/demo_users").json()["users"] == toy["user_ids"][:5]
    assert api.get("/demo_users", params={"n": 50}).json()["users"] == toy["user_ids"][:8]
    for n in (0, 51, "x"):
        assert api.get("/demo_users", params={"n": n}).status_code == 422


# ---------------------------------------------------------------------- /history
def test_history(api, toy):
    u = _user(toy)
    j = api.get("/history", params={"user_id": u, "limit": 50}).json()
    inter = toy["inter"]
    liked = inter[(inter["user_id"] == u) & (inter["label"] == 1) & (inter["ts"] < ts.T2)
                  & inter["item_id"].isin(toy["item_index"])]["item_id"]
    assert j["total"] == liked.nunique()
    assert {it["item_id"] for it in j["items"]} == set(liked)
    assert len(api.get("/history", params={"user_id": u, "limit": 1}).json()["items"]) == 1


def test_history_errors(api):
    r = api.get("/history", params={"user_id": "nobody"})
    assert r.status_code == 404 and "unknown user" in r.json()["detail"]
    for lim in (0, 51):
        assert api.get("/history", params={"user_id": "u00", "limit": lim}).status_code == 422
    assert api.get("/history").status_code == 422                     # user_id is required


# ---------------------------------------------------------------------- /recommend
def test_recommend_equals_pipeline(api, toy):
    for u in toy["user_ids"][:6]:
        for k in (1, 10, 50):
            want = toy["pipe"].recommend(u, k)
            j = api.get("/recommend", params={"user_id": u, "k": k}).json()
            assert [it["item_id"] for it in j["items"]] == [it["item_id"] for it in want["items"]]
            assert [it["position"] for it in j["items"]] == list(range(1, len(j["items"]) + 1))
            for a, b in zip(j["items"], want["items"]):
                assert a["ranker_score"] == pytest.approx(b["ranker_score"])
                assert a["tt_score"] == pytest.approx(b["tt_score"])
                assert a["is_cold"] == b["is_cold"]
            assert set(j["timings_ms"]) == {"retrieval", "rank", "rerank", "total"}


def test_recommend_errors(api):
    r = api.get("/recommend", params={"user_id": "nohist"})
    assert r.status_code == 404 and "unknown user" in r.json()["detail"]
    for k in (0, 51, -1, "ten"):
        assert api.get("/recommend", params={"user_id": "u00", "k": k}).status_code == 422


# ---------------------------------------------------------------------- /similar
def test_similar_never_returns_itself(api, toy):
    for item in ("i000", "i011", f"i{ts.NOT_IN_CATALOG:03d}", f"i{toy['cold_item']:03d}"):
        for k in (1, 10, 50):
            j = api.get("/similar", params={"item_id": item, "k": k}).json()
            ids = [it["item_id"] for it in j["items"]]
            assert item not in ids and len(ids) == k and len(set(ids)) == k
            assert f"i{ts.NOT_IN_CATALOG:03d}" not in ids             # only catalog items
            scores = [it["score"] for it in j["items"]]
            assert scores == sorted(scores, reverse=True)


def test_similar_errors(api):
    r = api.get("/similar", params={"item_id": "nope"})
    assert r.status_code == 404 and "unknown item" in r.json()["detail"]
    r = api.get("/similar", params={"item_id": ts.NO_META})          # no metadata -> not served
    assert r.status_code == 404
    for k in (0, 51):
        assert api.get("/similar", params={"item_id": "i000", "k": k}).status_code == 422


# ---------------------------------------------------------------------- missing files
def test_missing_folder_health_ok_others_503(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVAREC_SERVING_DIR", str(tmp_path / "does_not_exist"))
    with TestClient(app) as c:
        assert c.get("/health").json() == {"status": "ok"}
        info = c.get("/info")
        assert info.status_code == 200 and info.json()["loaded"] is False
        assert "serving_bundle.zip" in info.json()["message"]
        params = {"user_id": "u00", "item_id": "i000"}
        for path in ENDPOINTS[1:]:
            r = c.get(path, params=params)
            assert r.status_code == 503, path
            assert "serving_bundle.zip" in r.json()["detail"]


def test_missing_titles_give_valid_json(toy, tmp_path, monkeypatch):
    d = _copy(toy, tmp_path / "serving", toy["user_ids"][:3])
    t = pq.read_table(d / "items_meta.parquet").to_pydict()
    n = len(t["item_id"])
    t["title"] = [None if j % 2 else "" for j in range(n)]           # every title missing
    t["leaf_name"] = [None if j % 2 else "  " for j in range(n)]
    pq.write_table(pa.table(t), d / "items_meta.parquet")
    monkeypatch.setenv("NOVAREC_SERVING_DIR", str(d))
    u = toy["user_ids"][0]
    with TestClient(app) as c:
        for path, params in (("/recommend", {"user_id": u}), ("/history", {"user_id": u}),
                             ("/similar", {"item_id": "i000"})):
            r = c.get(path, params=params)
            assert r.status_code == 200, path
            assert "NaN" not in r.text and "Infinity" not in r.text
            j = json.loads(r.text, parse_constant=lambda s: pytest.fail(f"bad JSON {s}"))
            assert j["items"] and all(it["title"] is None and it["category"] is None
                                      for it in j["items"])


# ---------------------------------------------------------------------- no torch, demo script
def test_api_does_not_import_torch():
    code = ("import sys, novarec.serve.api; "
            "bad = [m for m in sys.modules if m == 'torch' or m.startswith('torch.')]; "
            "assert not bad, bad")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_demo_script_says_api_not_running(capsys):
    spec = importlib.util.spec_from_file_location("demo_requests",
                                                  ROOT / "scripts" / "serving" / "demo_requests.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--url", "http://127.0.0.1:9"]) == 1             # nothing listens there
    assert "not running" in capsys.readouterr().out
