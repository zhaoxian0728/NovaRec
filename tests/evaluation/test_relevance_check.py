"""scripts/evaluation/relevance_check.py on toy data (no real files, CPU).

The toy folder of step 5c is made by hand with the functions of step 5c, so nothing has to be trained.
"""
import csv
import io
import json

import numpy as np
import pandas as pd
import pytest
import yaml
from scripts.evaluation import confirm_version_2 as cf
from scripts.evaluation import relevance_check as rc

from novarec.config import ROOT, load_config
from novarec.v2_config import load_v2_config
from tests.retrieval.test_check_candidate_mix import files

OLD, NEW, POP = rc.OLD, rc.NEW, rc.POPULAR
STEP = "artifacts/v2/step5d"
MADE = {f"{STEP}/{x}" for x in ("ai_sheet.jsonl", "my_ratings.csv", "rating_guide.md", "secret_key.csv",
                                "sheets.json")}
SCORED = {f"{STEP}/relevance.json", "reports/v2/relevance.csv"}
T1, T2 = 200, 300
STEP_5D = {"max_likes_shown": 3, "my_people": 4, "my_products_each": 5,
           "points": {"relevant": 1.0, "partly": 0.5, "not": 0.0}, "min_agreement": 0.4}
TITLES = {0: None, 1: "", 2: "=SUM kit", 3: "1/2", 4: "Ball™ 10″ — 网球, \"new\"; blue", 5: "Two  spaces\nhere",
          6: "-5 F bag", 7: "2020"}


def toy_items():
    """40 products with metadata and 2 without. The products 30 to 39 are brand-new at T1."""
    n = 42
    return pd.DataFrame({
        "item_id": [f"B{j:03d}X" for j in range(n)], "title": [TITLES.get(j, f"Product {j}") for j in range(n)],
        "categories": [None if j == 8 else ["Sports & Outdoors", f"Area {j % 4}", f"Kind {j % 7}"]
                       for j in range(n)],
        "has_meta": [j < 40 for j in range(n)], "first_ts": [250 if 30 <= j < 40 else 5 for j in range(n)]})


def toy_events(users):
    """Every second product of a random draw is liked. The last user has only one like, without metadata."""
    rng, rows = np.random.default_rng(1), []
    for u in users[:-1]:
        for n, j in enumerate(rng.choice(42, 14, replace=False)):
            rows.append((u, f"B{j:03d}X", int(rng.integers(1, 200) if n < 9 else rng.integers(200, 400)),
                         int(n % 4 > 0)))
    rows += [(users[-1], "B041X", 50, 1), (users[-1], "B003X", 250, 1), (users[-1], "B004X", 60, 0)]
    return pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "label"])


class World:
    """A toy project after step 5c. lists: {system: positions, one row per person of the check group}."""

    def __init__(self, root, lists=None, picked=None, k=10, **step_5d):
        self.root, self.art, self.interim = root, root / "artifacts", root / "interim"
        self.c, self.d, self.reports = self.art / "v2/step5c", root / STEP, root / "reports/v2"
        self.users = [f"USER{j:02d}" for j in range(12)]
        self.picked = picked or [self.users[j] for j in (1, 2, 4, 5, 7, 8, 9, 11)]
        rng = np.random.default_rng(0)
        self.lists = lists or {name: np.array([rng.permutation(np.r_[:22, 30:34])[:15] for _ in self.users])
                               for name in rc.SYSTEMS}
        self.base = load_config()
        self.base["eval"] = {**self.base["eval"], "bootstrap_samples": 200, "k_rank": k}
        for p in (self.c, self.art / "features", self.interim, self.reports):
            p.mkdir(parents=True)
        self.v2 = root / "v2.yaml"
        settings = yaml.safe_load(rc.V2_YAML.read_text())
        settings["v2"]["step5d"] = {**STEP_5D, **step_5d}
        self.v2.write_text(yaml.safe_dump(settings, sort_keys=False))
        items = toy_items()
        items.to_parquet(self.interim / "items.parquet")
        self.ids = sorted(items.loc[items["has_meta"], "item_id"])
        (self.art / "features/item_index.json").write_text(json.dumps({i: j for j, i in enumerate(self.ids)}))
        (self.art / "cutoffs.json").write_text(json.dumps({"T0": 100.0, "T1": T1 + 0.0, "T2": T2 + 0.0}))
        for name, recs in self.lists.items():
            (self.c / f"top100_{name}.npz").write_bytes(cf.list_bytes(self.users, recs))
        (self.c / "people.json").write_text(json.dumps(self.users))
        (self.c / "relevance_people.json").write_text(json.dumps({"user_ids": self.picked}))
        (self.c / "confirmation.json").write_text("{}")
        self.set_events(toy_events(self.users))

    def set_events(self, inter):
        inter.to_parquet(self.interim / "interactions.parquet")
        must = cf.must_match_files(self.interim, self.art, self.c, {"configs/v2.yaml": self.v2})
        record = {"relevance_people.json": self.c / "relevance_people.json",
                  "features/item_index.json": self.art / "features/item_index.json"}
        (self.c / "manifest.json").write_text(json.dumps({
            "must_match": {**{x: cf.ft.sha256(p) for x, p in must.items()}, "configs/v2.yaml": "older"},
            "record_only": {x: cf.ft.sha256(p) for x, p in record.items()}}))

    def make(self, **kw):
        return rc.make_sheets(str(self.interim), str(self.art),
                              **{"cfg": self.base, "v2_path": self.v2, "commit": "toyA", **kw})

    def score(self, **kw):
        return rc.score(str(self.art), str(self.reports),
                        **{"cfg": self.base, "v2_path": self.v2, "commit": "toyB", **kw})

    def key(self):
        with open(self.d / rc.KEY, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def sheet(self):
        return [json.loads(x) for x in (self.d / rc.AI_SHEET).read_text(encoding="utf-8").splitlines()]

    def mine(self):
        return list(csv.DictReader(io.StringIO((self.d / rc.MINE).read_bytes().decode("utf-8-sig"), newline="")))

    def write_mine(self, rows, encoding="utf-8-sig", delimiter=","):
        f = io.StringIO(newline="")
        w = csv.DictWriter(f, rc.MY_COLUMNS, delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)
        (self.d / rc.MINE).write_bytes(f.getvalue().encode(encoding, errors="replace"))

    def rate(self, ai=None, mine=None):
        """Fill in both files. ai, mine: functions of a row of the secret key."""
        def some(r):
            return rc.LABELS[int(r["item_id"][1:4]) % 3]
        key = {r["row_id"]: r for r in self.key()}
        ai = ai or some
        rows = [{"row_id": i, "rating": ai(r), "reason": "same sport, I think"} for i, r in key.items()]
        (self.d / rc.AI).write_bytes(rc.csv_bytes(rows))
        self.write_mine([{**r, "my_rating": (mine or ai)(key[r["row_id"]])} for r in self.mine()])


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


@pytest.fixture
def rated(world):
    world.make()
    world.rate()
    return world


def new_files(root, before):
    return {p.relative_to(root).as_posix() for p in set(files(root)) - set(before)}


# ---------------------------------------------------------------------- end to end
def test_only_the_new_files_appear_and_old_ones_stay(world, capsys):
    repo = [ROOT / "reports", ROOT / "configs"]
    before, repo_before = files(world.root), files(*repo)
    out = world.make()
    text = capsys.readouterr().out
    assert new_files(world.root, before) == MADE
    for name in (OLD, NEW, POP, "opularity"):                      # nothing shows who chose a product
        assert name not in text
    n = out["counts"]
    assert n["characters"] == len((world.d / rc.AI_SHEET).read_bytes().decode())
    assert f"in ai_sheet.jsonl: {n['products']}" in text and f"{n['characters']:,} characters" in text
    assert n["no_likes"] == 1 and "with no like to show: 1." in text and n["few_likes"] >= 1

    world.rate()
    (world.d / rc.AI).replace(world.root / "ai.csv")               # a new file of the user, not of the script
    (world.root / "ai.csv").replace(world.d / rc.AI)
    ready = files(world.root)
    world.score()
    text = capsys.readouterr().out
    assert new_files(world.root, ready) == SCORED
    after = files(world.root)
    assert {p: after[p] for p in ready} == ready and {p: after[p] for p in before} == before
    assert files(*repo) == repo_before
    for words in ("titles and categories", "not that the person would buy it", "small group", "UNSTABLE",
                  "does not change the decision of step 5c", "I rated only 20 products"):
        assert words in text
    # first the agreement, then the result
    assert text.index("Kappa") < text.index("AI: relevant") < text.index("=== 2. Main result") < text.index(
        f"{NEW} minus {OLD}")


def test_scoring_needs_only_the_folder_of_this_step(rated):
    for p in [*rated.interim.iterdir(), *rated.c.iterdir(), rated.art / "cutoffs.json"]:
        p.unlink()
    rated.score()
    assert (rated.d / rc.RESULT).exists()


# ---------------------------------------------------------------------- the sheets
def test_the_sheets_hold_the_three_top_10s_and_the_key_leads_back(world):
    world.make()
    sheet, key = world.sheet(), world.key()
    assert [p["person"] for p in sheet] == [f"p{j:03d}" for j in range(1, 9)]
    assert all(list(p) == ["person", "likes", "products"] for p in sheet)
    assert [x["row_id"] for p in sheet for x in p["products"]] == [r["row_id"] for r in key]
    orders = []
    for n, (person, user) in enumerate(zip(sheet, world.picked), 1):
        rows = [r for r in key if r["row_id"].startswith(f"p{n:03d}_")]
        assert [r["row_id"] for r in rows] == [f"p{n:03d}_{j:02d}" for j in range(1, len(rows) + 1)]
        tops = {s: [world.ids[i] for i in world.lists[s][world.users.index(user)][:10]] for s in rc.SYSTEMS}
        ids = [r["item_id"] for r in rows]
        assert len(ids) == len(set(ids)) and set(ids) == set().union(*tops.values())
        for s, top in tops.items():
            ranked = {int(r[f"rank_{s}"]): r["item_id"] for r in rows if r[f"rank_{s}"]}
            assert [ranked[j] for j in range(1, 11)] == top and len(ranked) == 10
        assert [r["brand_new"] for r in rows] == [str(int(30 <= int(i[1:4]) < 40)) for i in ids]
        for r, x in zip(rows, person["products"]):
            assert list(x) == ["row_id", "title", "category"]
            j = int(r["item_id"][1:4])
            assert x["title"] == {0: "(no title)", 1: "(no title)", 5: "Two spaces here"}.get(
                j, TITLES.get(j, f"Product {j}"))
            assert x["category"] == ("(no category)" if j == 8 else
                                     f"Sports & Outdoors > Area {j % 4} > Kind {j % 7}")
        orders.append(ids == sorted(ids))
    assert not any(orders)                                         # shuffled
    assert {r["brand_new"] for r in key} == {"0", "1"}


def test_my_sheet_is_a_part_of_the_ai_sheet(world):
    world.make()
    mine, sheet = world.mine(), world.sheet()
    assert (world.d / rc.MINE).read_bytes().startswith(b"\xef\xbb\xbf")          # Excel needs this mark
    assert list(mine[0]) == rc.MY_COLUMNS and {r["my_rating"] for r in mine} == {""}
    people = [r["row_id"][:4] for r in mine]
    assert len(set(people)) == 4 and all(people.count(p) == 5 for p in people)
    assert len({r["row_id"] for r in mine}) == 20
    products = {x["row_id"]: (x, p) for p in sheet for x in p["products"]}
    for r in mine:
        x, p = products[r["row_id"]]
        assert r["product"].strip('"') == x["title"].strip('"') and r["category"] == x["category"]
        if p["likes"][0]["title"] == rc.NO_LIKES:
            assert r["liked_products"] == rc.NO_LIKES
        else:
            assert r["liked_products"] == " || ".join(
                f"{n}) {y['title']} [{y['category']}]" for n, y in enumerate(p["likes"], 1))


def test_a_person_without_a_like_stays_in_both_sheets(tmp_path):
    w = World(tmp_path, my_people=8)                               # everybody is in my sheet
    out = w.make()
    assert w.sheet()[-1]["likes"] == [{"title": "(no liked product to show)", "category": ""}]
    assert len(w.sheet()[-1]["products"]) >= 10 and out["counts"]["no_likes"] == 1
    last = [r for r in w.mine() if r["row_id"].startswith("p008_")]
    assert len(last) == 5 and {r["liked_products"] for r in last} == {"(no liked product to show)"}


def test_nothing_secret_is_in_the_sheets(world):
    world.make()
    for name in (rc.AI_SHEET, rc.MINE):
        text = (world.d / name).read_text(encoding="utf-8").lower()
        for secret in ("user", "version", "popular", "v2", "brand", "cold", "rank", "_new",
                       *(i.lower() for i in toy_items()["item_id"])):
            assert secret not in text, (secret, name)


def test_excel_reads_every_product_as_text():
    assert [rc.excel_text(x) for x in ("=SUM kit", "-5 F bag", "+1 pad", "@home", "1/2", "2020", "2 balls")] == [
        '"=SUM kit"', '"-5 F bag"', '"+1 pad"', '"@home"', '"1/2"', '"2020"', "2 balls"]


def test_the_rating_guide_is_exactly_the_given_text(world):
    world.make()
    text = (world.d / rc.GUIDE).read_bytes().decode()
    lines = text.split("\n")
    assert text == rc.GUIDE_TEXT and "\r" not in text and len(lines) == 8 and lines[1] == lines[5] == lines[7] == ""
    assert lines[0] == "Read what the person liked. Then rate each product on its own."
    assert [x.split(":")[0] for x in lines[2:5]] == rc.LABELS
    assert lines[2].endswith("something used together with it, another product of that kind, or a refill.")
    assert lines[3].endswith("or it is a near copy of something people need only once.")
    assert lines[6].endswith("If you are unsure between two ratings, choose the lower one.")


# ---------------------------------------------------------------------- likes and leakage
def test_the_newest_likes_before_t1(tmp_path):
    rows = [("a", "i1", 10, 1), ("a", "i2", 199, 1), ("a", "i3", 200, 1), ("a", "i4", 50, 1),
            ("a", "i5", 60, 0), ("a", "no meta", 70, 1), ("a", "i6", 50, 1), ("b", "i1", 250, 1),
            ("c", "i1", 5, 1)]
    path = tmp_path / "x.parquet"
    pd.DataFrame(rows, columns=["user_id", "item_id", "ts", "label"]).to_parquet(path)
    index = {f"i{j}": j for j in range(9)}
    assert rc.newest_likes(path, ["b", "a"], 200.0, index, 10) == {"b": [], "a": ["i2", "i6", "i4", "i1"]}
    assert rc.newest_likes(path, ["a"], 200.0, index, 2) == {"a": ["i2", "i6"]}
    assert rc.newest_likes(path, ["a"], 199.0, index, 2) == {"a": ["i6", "i4"]}


def test_events_from_t1_on_change_no_sheet(world, tmp_path):
    inter = toy_events(world.users)
    late, changed = inter["ts"] >= T1, inter.copy()
    changed.loc[late, ["item_id", "label"]] = ["B009X", 1]
    changed = pd.concat([changed, pd.DataFrame({"user_id": world.users, "item_id": "B010X", "ts": T1,
                                                "label": 1})], ignore_index=True)
    early = inter.assign(item_id=inter["item_id"].where(late, "B011X"))
    made = []
    for n, events in enumerate((inter, changed, early)):
        w = World(tmp_path / str(n))
        w.set_events(events)
        w.make()
        made.append({p.name: p.read_bytes() for p in w.d.iterdir()})
    assert late.any() and made[0] == made[1]
    assert made[0][rc.AI_SHEET] != made[2][rc.AI_SHEET]            # the test can fail


# ---------------------------------------------------------------------- made once
def test_the_same_files_from_scratch(tmp_path):
    made = []
    for x in "ab":
        w = World(tmp_path / x)
        w.make()
        made.append({p.name: p.read_bytes() for p in w.d.iterdir()})
    assert made[0] == made[1] and len(made[0]) == 5


@pytest.mark.parametrize("keep", [None, rc.MINE, rc.SHEETS])
def test_existing_sheets_are_never_overwritten(rated, keep):
    for p in rated.d.iterdir():
        if keep and p.name != keep:
            p.unlink()
    before = files(rated.root)
    with pytest.raises(SystemExit, match="finished ratings stay") as e:
        rated.make()
    assert files(rated.root) == before and ("did not finish" in str(e.value)) == (keep == rc.MINE)


def make_stops(world, message, **kw):
    before = files(world.root)
    with pytest.raises(SystemExit, match=message):
        world.make(**kw)
    assert files(world.root) == before and not world.d.exists()


@pytest.mark.parametrize("name", [*(f"artifacts/v2/step5c/top100_{x}.npz" for x in rc.SYSTEMS),
                                  "artifacts/v2/step5c/people.json", "artifacts/v2/step5c/relevance_people.json",
                                  "interim/items.parquet", "interim/interactions.parquet",
                                  "artifacts/cutoffs.json", "artifacts/features/item_index.json"])
@pytest.mark.parametrize("how", ["changed", "missing"])
def test_make_stops_if_a_file_of_step_5c_changed(world, name, how):
    path = world.root / name
    path.unlink() if how == "missing" else path.write_bytes(path.read_bytes() + b"\n")
    make_stops(world, f"missing or changed after step 5c: .*{path.name}")


def test_make_stops_without_a_finished_step_5c(world, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(rc.ft, "git_state", lambda repo: ("abc", True))
        make_stops(world, "uncommitted changes", commit=None)
    (world.c / "manifest.json").write_text("{")
    make_stops(world, "manifest.json is missing or unreadable")
    (world.c / "confirmation.json").unlink()
    make_stops(world, "Finish step 5c first")


@pytest.mark.parametrize("bad", [-1, "twice"])
def test_make_stops_if_a_top_10_is_not_full(tmp_path, bad):
    w = World(tmp_path / "a")
    w.lists[NEW][1, 9] = w.lists[NEW][1, 0] if bad == "twice" else bad
    make_stops(World(tmp_path / "b", lists=w.lists), "does not hold 10 different products")


def test_make_stops_if_there_are_too_few_people(tmp_path):
    make_stops(World(tmp_path, my_people=9), "cannot draw 9 people")


# ---------------------------------------------------------------------- scoring by hand
def test_every_number_by_hand(tmp_path):
    """Two people, a top 2. Products: a = 10, b = 11, c = 12 and the brand-new d = 30."""
    a, b, c, d = 10, 11, 12, 30
    lists = {OLD: [[a, b], [a, c]], NEW: [[b, c], [d, c]], POP: [[a, d], [a, d]]}
    w = World(tmp_path, k=2, my_people=2, my_products_each=3, picked=["USER00", "USER01"],
              lists={s: np.array(x + [[a, b]] * 10) for s, x in lists.items()})
    w.make()
    says = {("p001", a): "not", ("p001", b): "relevant", ("p001", c): "partly", ("p001", d): "not",
            ("p002", a): "partly", ("p002", c): "relevant", ("p002", d): "relevant"}
    w.rate(ai=lambda r: says[(r["row_id"][:4], int(r["item_id"][1:4]))], mine=lambda r: "Partly")
    out = w.score()
    t = pd.read_csv(w.reports / "relevance.csv").fillna({"system": "", "against": ""})
    pd.testing.assert_frame_equal(t, out["table"], check_dtype=False)
    assert not t.duplicated(["part", "system", "against", "metric"]).any() and t["unstable"].all()
    value = t.set_index(["part", "system", "against", "metric"])["value"]
    # version 1: (0 + 1) / 2 and (0.5 + 1) / 2; version 2: (1 + 0.5) / 2 and 1; popularity: 0 and 0.75
    points = {OLD: [0.5, 0.75], NEW: [0.75, 1.0], POP: [0.0, 0.75]}
    for s, x in points.items():
        assert value[("score", s, "", "points")] == pytest.approx(np.mean(x))
    for s, other in ((NEW, OLD), (NEW, POP), (OLD, POP)):
        d_ = np.subtract(points[s], points[other])
        r = t[(t["part"] == "difference") & (t["system"] == s) & (t["against"] == other)].iloc[0]
        assert r["value"] == pytest.approx(d_.mean()) and r["n_people"] == 2 and r["n_products"] == 4
        assert (r["ci_lo"], r["ci_hi"]) == pytest.approx((d_.min(), d_.max()))   # only 2 people
    shares = {OLD: (0.5, 0.25, 0.25), NEW: (0.75, 0.25, 0.0), POP: (0.25, 0.25, 0.5)}
    for s, x in shares.items():
        assert [value[("share", s, "", y)] for y in rc.LABELS] == pytest.approx(x)
    # only version 2: c for p001, d for p002; only version 1: a and a; both: b for p001, c for p002
    assert [value[("shown_by", "", "", x)] for x in (f"only_{NEW}", f"only_{OLD}", "both")] == pytest.approx(
        [0.75, 0.25, 1.0])
    new = {s: (value[("brand_new", s, "", "brand_new")], value[("brand_new", s, "", "other")])
           for s in rc.SYSTEMS}
    assert np.isnan(new[OLD][0]) and new[OLD][1] == pytest.approx(0.625)
    assert new[NEW] == pytest.approx((1.0, 2.5 / 3)) and new[POP] == pytest.approx((0.5, 0.25))
    assert value[("agreement", "", "", "my_points")] == 0.5
    assert t.loc[t["part"] == "agreement_table", "value"].sum() == 6
    done = json.loads((w.d / rc.RESULT).read_text())
    assert done == out["result"] and done["main_difference"] == "clearly higher"
    assert done["difference"]["value"] == pytest.approx(0.25)
    assert (done["sheets_commit"], done["git_commit"]) == ("toyA", "toyB")
    assert done["rating_files"] == {x: cf.ft.sha256(w.d / x) for x in (rc.MINE, rc.AI)}


def test_agreement_by_hand():
    me, ai = (dict(enumerate(x)) for x in (
        ["relevant", "relevant", "partly", "not", "not"], ["relevant", "partly", "partly", "not", "relevant"]))
    out = rc.agreement(me, {**ai, 9: "not"}, STEP_5D["points"])    # a product I did not rate is ignored
    # observed distance (0 + 1 + 0 + 0 + 2) / 5 = 0.6; by chance 23 / 25 = 0.92
    assert out["kappa"] == pytest.approx(1 - 0.6 / 0.92) and out["same"] == 0.6 and out["n"] == 5
    assert out["table"].tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 1]]      # rows = me, columns = the AI
    assert (out["my_points"], out["ai_points"]) == pytest.approx((0.5, 0.6))


def test_kappa_that_cannot_be_calculated(rated, capsys):
    rated.rate(ai=lambda r: "partly")
    out = rated.score()
    text = capsys.readouterr().out
    assert out["result"]["kappa"] is None and out["result"]["ai_ratings"] == rc.NOT_RELIABLE
    assert "cannot be calculated" in text and "Do not rely on it" in text and "=== 2. Main result" in text
    assert out["result"]["main_difference"] == "not clear"         # every difference is 0


@pytest.mark.parametrize("kappa, usable", [(0.4, True), (1.0, True), (0.399, False), (-0.2, False), (None, False)])
def test_conclusion_about_the_agreement(kappa, usable):
    assert rc.decide(kappa, -1, 1, 0.4)[0] == (
        "the AI ratings can be used" if usable
        else "the AI and I do not agree enough, so the AI result is not reliable")


@pytest.mark.parametrize("lo, hi, words", [
    (0.01, 0.2, "clearly higher"), (-0.2, -0.01, "clearly lower"), (-0.1, 0.1, "not clear"),
    (0.0, 0.1, "not clear"), (-0.1, 0.0, "not clear"), (np.nan, np.nan, "not clear")])
def test_conclusion_about_the_difference(lo, hi, words):
    assert rc.decide(0.5, lo, hi, 0.4)[1] == words


# ---------------------------------------------------------------------- rating files: accepted
def test_capital_letters_short_forms_semicolons_and_byte_order_marks(rated):
    want = rated.score()["result"]
    (rated.d / rc.RESULT).unlink()
    mine, ai = rated.mine(), (rated.d / rc.AI).read_bytes().decode()
    for n, r in enumerate(mine):
        r["my_rating"] = (r["my_rating"][0].upper(), r["my_rating"][0], f" {r['my_rating'].upper()} ")[n % 3]
    for encoding, delimiter in (("utf-8-sig", ";"), ("utf-8", ","), ("cp1252", ";"), ("utf-8-sig", ",")):
        rated.write_mine(mine[::-1], encoding, delimiter)          # sorted in another way in Excel
        with open(rated.d / rc.MINE, "ab") as f:
            f.write(delimiter.encode() * 4 + b"\r\n")              # an empty line at the end
        text = ai.replace("relevant", "Relevant").replace("not", "NOT")
        rows = list(csv.reader(io.StringIO(text)))
        f = io.StringIO(newline="")
        csv.writer(f, delimiter=delimiter).writerows(rows)
        (rated.d / rc.AI).write_bytes(f.getvalue().encode(encoding))
        got = rated.score()["result"]
        (rated.d / rc.RESULT).unlink()
        assert {**got, "rating_files": 0} == {**want, "rating_files": 0}


# ---------------------------------------------------------------------- rating files: stops
def score_stops(world, capsys, *messages, **kw):
    """The script stops, prints no result and saves nothing. Returns the message."""
    capsys.readouterr()
    before = files(world.root)
    with pytest.raises(SystemExit) as e:
        world.score(**kw)
    text = str(e.value)
    assert files(world.root) == before and capsys.readouterr().out == ""
    for m in messages:
        assert m in text, text
    return text


def edit_ai(world, change):
    rows = list(csv.DictReader(io.StringIO((world.d / rc.AI).read_bytes().decode(), newline="")))
    rows = change(rows) or rows
    (world.d / rc.AI).write_bytes(rc.csv_bytes(rows))
    return rows


def test_all_problems_of_both_files_are_listed_at_once(rated, capsys):
    mine = rated.mine()
    ids = [r["row_id"] for r in mine]
    mine[0]["my_rating"], mine[1]["my_rating"], mine[2]["row_id"] = "", "x", "p999_01"
    mine[4]["product"] = "Another product"
    rated.write_mine([*mine, mine[3]])

    def change(rows):
        rows[0]["rating"], rows[1]["rating"], rows[2]["rating"] = "", "good", "r"
        return [*rows[:-1], rows[5]]
    ai = edit_ai(rated, change)
    last = rated.key()[-1]["row_id"]
    text = score_stops(
        rated, capsys, "my_ratings.csv: 6, ai_ratings.csv: 5",
        f"my_ratings.csv, {ids[0]}: the rating is missing", f"my_ratings.csv, {ids[1]}: unknown rating \"x\"",
        "my_ratings.csv, p999_01: this row_id is not in the sheet", f"my_ratings.csv, {ids[2]}: this row is missing",
        f"my_ratings.csv, {ids[3]}: rated more than once",
        f"my_ratings.csv, {ids[4]}: the text in product changed",
        f"ai_ratings.csv, {ai[0]['row_id']}: the rating is missing",
        f"ai_ratings.csv, {ai[1]['row_id']}: unknown rating \"good\"",
        f"ai_ratings.csv, {ai[2]['row_id']}: unknown rating \"r\"",          # short forms: only in my file
        f"ai_ratings.csv, {ai[5]['row_id']}: rated more than once",
        f"ai_ratings.csv, {last}: this row is missing")
    assert "more" not in text.replace("more than once", "") and text.count("\n") == 11


def test_at_most_20_problems_are_shown(rated, capsys):
    rated.write_mine([{**r, "my_rating": ""} for r in rated.mine()])
    edit_ai(rated, lambda rows: [r.update(rating="?") for r in rows[:7]] and rows)
    text = score_stops(rated, capsys, "my_ratings.csv: 20, ai_ratings.csv: 7", "... and 7 more")
    assert text.count("\n") == 21


@pytest.mark.parametrize("name", [rc.MINE, rc.AI])
def test_score_stops_if_a_rating_file_is_missing_or_has_wrong_columns(rated, capsys, name):
    path = rated.d / name
    path.write_bytes(path.read_bytes().replace(b"rating", b"stars", 1))
    score_stops(rated, capsys, f"{name}, the first line must hold each of these columns once")
    path.write_bytes(b"")
    score_stops(rated, capsys, f"{name}, the first line")
    path.unlink()
    score_stops(rated, capsys, f"{name}, the file is missing")


def test_score_stops_if_a_text_with_a_comma_has_no_quotes(rated, capsys):
    path = rated.d / rc.AI
    path.write_bytes(path.read_bytes().replace(b'"same sport, I think"', b"same sport, I think", 1))
    score_stops(rated, capsys, "ai_ratings.csv, p001_01: more cells than columns")


@pytest.mark.parametrize("name", [rc.AI_SHEET, rc.GUIDE, rc.KEY])
@pytest.mark.parametrize("how", ["changed", "missing"])
def test_score_stops_if_a_sheet_changed(rated, capsys, name, how):
    path = rated.d / name
    path.unlink() if how == "missing" else path.write_bytes(path.read_bytes() + b" ")
    score_stops(rated, capsys, f"missing or changed after --make-sheets: {name}")


@pytest.mark.parametrize("column", ["liked_products", "product", "category"])
def test_score_stops_if_a_text_in_my_sheet_changed(rated, capsys, column):
    rows = rated.mine()
    rows[7][column] += " x"
    rated.write_mine(rows)
    score_stops(rated, capsys, f"{rows[7]['row_id']}: the text in {column} changed")


def test_score_stops_without_sheets_or_with_other_settings(rated, capsys, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(rc.ft, "git_state", lambda repo: ("abc", True))
        score_stops(rated, capsys, "uncommitted changes", commit=None)
    v2 = rated.v2.read_text()
    rated.v2.write_text(v2.replace("partly: 0.5", "partly: 0.6"))
    score_stops(rated, capsys, "the settings changed after the sheets were made")
    rated.v2.write_text(v2)
    (rated.d / rc.SHEETS).write_text("{}")
    score_stops(rated, capsys, "sheets.json is unreadable")
    (rated.d / rc.SHEETS).unlink()
    score_stops(rated, capsys, "Run --make-sheets first")


# ---------------------------------------------------------------------- after the result was seen
def test_scoring_again_with_the_same_files_gives_the_same_result(rated, capsys):
    first = rated.score()
    text, before = capsys.readouterr().out, files(rated.root)
    (rated.reports / "relevance.csv").unlink()                     # on Colab, reports/ is lost after a break
    again = rated.score(commit="later")
    assert files(rated.root) == before and again["result"] == first["result"]
    other = capsys.readouterr().out
    assert other.split("=== 1.")[1].split("\nSaved")[0] == text.split("=== 1.")[1].split("\nSaved")[0]
    assert "the same as in relevance.json" in other and "the same as in" not in text


@pytest.mark.parametrize("name", [rc.MINE, rc.AI])
@pytest.mark.parametrize("how", ["changed", "missing"])
def test_ratings_may_not_be_changed_after_the_result_was_seen(rated, capsys, name, how):
    rated.score()
    old = (rated.d / name).read_bytes()
    if how == "missing":
        (rated.d / name).unlink()
    elif name == rc.AI:
        edit_ai(rated, lambda rows: rows[0].update(rating="not" if rows[0]["rating"] != "not" else "partly"))
    else:
        rows = rated.mine()
        rows[0]["my_rating"] = "n" if rows[0]["my_rating"] != "not" else "p"
        rated.write_mine(rows)
    score_stops(rated, capsys, f"{name} changed after the result was saved",
                "Ratings may not be changed after the result was seen")
    (rated.d / name).write_bytes(old)
    rated.score()


def test_the_result_is_saved_before_it_is_printed(rated, monkeypatch):
    def crash(*a, **kw):
        raise OSError("crash")
    monkeypatch.setattr(rc, "print_agreement", crash)
    with pytest.raises(OSError, match="crash"):
        rated.score()
    assert (rated.d / rc.RESULT).exists()


# ---------------------------------------------------------------------- a partial check by me
ME = ["relevant", "relevant", "partly", "not", "not"]
OTHER = ["relevant", "partly", "partly", "not", "relevant"]
MY_ROWS = [0, 1, 2, 5, 6]                                          # 5 of my 20 rows, from 2 of my 4 people


def rate_a_part(world, mine=ME, ai=OTHER, rest="not"):
    """I rate only MY_ROWS. rest: the AI rating of the rows that I left empty."""
    rows = world.mine()
    for r in rows:
        r["my_rating"] = ""
    for n, x in zip(MY_ROWS, mine):
        rows[n]["my_rating"] = x
    world.write_mine(rows)
    says = {r["row_id"]: rest for r in rows} | {rows[n]["row_id"]: x for n, x in zip(MY_ROWS, ai)}
    edit_ai(world, lambda t: [r.update(rating=says.get(r["row_id"], r["rating"])) for r in t] and t)


@pytest.fixture
def part(rated):
    rate_a_part(rated)
    return rated


def test_partial_agreement_by_hand(part, capsys):
    out = part.score(partial=True)
    text = capsys.readouterr().out
    t = pd.read_csv(part.reports / "relevance.csv")
    mine = t[t["part"].isin(["agreement", "agreement_table"])]
    assert set(mine["n_products"]) == {5} and set(mine["n_people"]) == {2} and len(mine) == 13
    value = mine.set_index("metric")["value"]
    # as in test_agreement_by_hand: observed distance 0.6, by chance 0.92
    assert value["kappa"] == pytest.approx(1 - 0.6 / 0.92) and value["same_rating"] == pytest.approx(0.6)
    assert (value["my_points"], value["ai_points"]) == pytest.approx((0.5, 0.6))
    assert [[value[f"me_{a}_ai_{b}"] for b in rc.LABELS] for a in rc.LABELS] == [[1, 1, 0], [0, 1, 0], [1, 0, 1]]

    note = ("Partial check: one person, who is not an expert and is not sure that every rating is right, rated 5 of "
            "the 20 planned products, from 2 people. The other rows are empty and were not used. This was decided on "
            "2026-12-26, before any result was seen. With so few products, kappa itself is uncertain. The AI that "
            "rated also helped to plan version 2, so it is not an independent judge.")
    done = json.loads((part.d / rc.RESULT).read_text())
    assert done == out["result"] and done["mode"] == "partial" and done["note"] == note
    assert (done["n_my_products"], done["n_my_products_planned"], done["n_people"]) == (5, 20, 8)
    assert text.startswith(note) and note in text.split("=== Summary in plain words ===")[1]
    assert text.count(note) == 2 and "Both rating files are complete" not in text
    assert "The 5 products that we both rated" in text and "I rated only 5 products" in text


def test_a_partial_check_changes_only_the_agreement(part, tmp_path):
    ai = (part.d / rc.AI).read_bytes()
    some = part.score(partial=True)["table"]
    full = World(tmp_path / "full")
    full.make()
    full.rate()
    (full.d / rc.AI).write_bytes(ai)
    out = full.score()
    parts = ["score", "difference", "share", "shown_by", "brand_new"]
    a, b = (t[t["part"].isin(parts)].reset_index(drop=True) for t in (some, out["table"]))
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert set(a["part"]) == set(parts) and len(some) == len(a) + 13
    assert out["result"]["mode"] == "complete" and not {"note", "n_my_products_planned"} & set(out["result"])


def test_empty_columns_that_excel_added(part):
    want = part.score(partial=True)["result"]
    (part.d / rc.RESULT).unlink()
    for delimiter in ",;":
        f = io.StringIO(newline="")
        w = csv.writer(f, delimiter=delimiter)
        w.writerow([*rc.MY_COLUMNS[:-1], *[""] * 12, "my_rating"])
        w.writerows([*(r[c] for c in rc.MY_COLUMNS[:-1]), *[""] * 12, r["my_rating"]] for r in part.mine())
        old = (part.d / rc.MINE).read_bytes()
        (part.d / rc.MINE).write_bytes(f.getvalue().encode("utf-8-sig"))
        got = part.score(partial=True)["result"]
        assert {**got, "rating_files": 0} == {**want, "rating_files": 0}
        (part.d / rc.RESULT).unlink()
        (part.d / rc.MINE).write_bytes(old)


def test_partial_stops_if_no_row_or_every_row_is_rated(rated, capsys):
    score_stops(rated, capsys, "every product in my_ratings.csv is rated", "Use --score without --partial",
                partial=True)
    rated.write_mine([{**r, "my_rating": " "} for r in rated.mine()])
    score_stops(rated, capsys, "no product in my_ratings.csv is rated", partial=True)


def test_partial_still_finds_every_other_problem(part, capsys):
    good, ids = part.mine(), [r["row_id"] for r in part.mine()]

    def stops(change, *messages):
        rows = [dict(r) for r in good]
        part.write_mine(change(rows) or rows)
        text = score_stops(part, capsys, *messages, partial=True)
        assert "the rating is missing" not in text
    stops(lambda t: t[0].update(my_rating="x"), f"my_ratings.csv, {ids[0]}: unknown rating \"x\"")
    stops(lambda t: [*t, t[0]], f"my_ratings.csv, {ids[0]}: rated more than once")
    stops(lambda t: [*t, {**t[3], "my_rating": "n"}], f"my_ratings.csv, {ids[3]}: rated more than once")
    stops(lambda t: t[:3] + t[4:], f"my_ratings.csv, {ids[3]}: this row is missing")       # an empty row
    stops(lambda t: t[3].update(row_id="p999_01"), "my_ratings.csv, p999_01: this row_id is not in the sheet")
    stops(lambda t: t[3].update(product="Other"), f"my_ratings.csv, {ids[3]}: the text in product changed")

    part.write_mine(good)
    ai = (part.d / rc.AI).read_bytes()
    first = edit_ai(part, lambda t: t[0].update(rating=""))[0]["row_id"]
    score_stops(part, capsys, "my_ratings.csv: 0, ai_ratings.csv: 1",
                f"ai_ratings.csv, {first}: the rating is missing", partial=True)
    (part.d / rc.AI).write_bytes(ai)
    edit_ai(part, lambda t: t[1:])
    score_stops(part, capsys, f"ai_ratings.csv, {first}: this row is missing", partial=True)


def test_one_empty_rating_still_stops_without_partial(rated, capsys):
    rows = rated.mine()
    rows[4]["my_rating"] = ""
    rated.write_mine(rows)
    score_stops(rated, capsys, "my_ratings.csv: 1, ai_ratings.csv: 0",
                f"my_ratings.csv, {rows[4]['row_id']}: the rating is missing")


@pytest.mark.parametrize("mine, ai, trust, words", [
    (ME, ME, rc.USABLE, "Kappa is 1.000"), (ME, OTHER, rc.NOT_RELIABLE, "Kappa is 0.348"),
    (["not"] * 5, ["not"] * 5, rc.NOT_RELIABLE, "Kappa cannot be calculated")])
def test_conclusion_of_a_partial_check(rated, capsys, mine, ai, trust, words):
    rate_a_part(rated, mine, ai, rest="partly")
    out = rated.score(partial=True)
    text = capsys.readouterr().out
    assert out["result"]["ai_ratings"] == trust and f"{words}: {trust}." in text
    assert (out["result"]["kappa"] is None) == ("cannot" in words)
    assert ("Do not rely on it" in text) == (trust == rc.NOT_RELIABLE)


def test_no_row_can_be_filled_in_after_a_partial_result(part, capsys):
    first = part.score(partial=True)
    before = files(part.root)
    capsys.readouterr()
    again = part.score(partial=True, commit="later")
    text = capsys.readouterr().out
    assert again["result"] == first["result"] and files(part.root) == before
    assert text.startswith("Partial check") and "the same as in relevance.json" in text
    rows, old = part.mine(), (part.d / rc.MINE).read_bytes()
    rows[3]["my_rating"] = "partly"
    everything = [{**r, "my_rating": r["my_rating"] or "n"} for r in rows]
    for changed in (rows, everything):
        part.write_mine(changed)
        for partial in (True, False):
            score_stops(part, capsys, "my_ratings.csv changed after the result was saved", partial=partial)
    (part.d / rc.MINE).write_bytes(old)
    score_stops(part, capsys, "the rating is missing")             # the same files, but without --partial
    part.score(partial=True)
    assert files(part.root) == before


def test_a_partial_result_is_saved_before_it_is_printed(part, monkeypatch, capsys):
    def crash(*a, **kw):
        assert capsys.readouterr().out == ""
        raise OSError("crash")
    monkeypatch.setattr("builtins.print", crash)
    with pytest.raises(OSError, match="crash"):
        part.score(partial=True)
    assert json.loads((part.d / rc.RESULT).read_text())["mode"] == "partial"


def test_partial_works_only_with_score(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(rc, "make_sheets", lambda *a, **kw: calls.append("make"))
    monkeypatch.setattr(rc, "score", lambda *a, **kw: calls.append(kw["partial"]))
    with pytest.raises(SystemExit) as e:
        rc.main(["--make-sheets", "--partial"])
    assert e.value.code == 2 and "--partial works only with --score" in capsys.readouterr().err and not calls
    for args in (["--score", "--partial"], ["--score"], ["--make-sheets"]):
        rc.main(args)
    assert calls == [True, False, "make"]


# ---------------------------------------------------------------------- settings
def test_the_real_settings():
    cfg = load_v2_config(rc.tw.load_final())
    s = rc.settings_of(cfg)
    assert s["step5d"] == {"max_likes_shown": 10, "my_people": 30, "my_products_each": 5,
                           "points": {"relevant": 1.0, "partly": 0.5, "not": 0.0}, "min_agreement": 0.4}
    assert (s["seed"], s["k"], s["bootstrap_samples"], s["ci_level"]) == (42, 10, 1000, 0.95)
    assert s["step5d"]["my_people"] * s["step5d"]["my_products_each"] == 150


@pytest.mark.parametrize("wrong", [{"points": {"relevant": 1.0, "not": 0.0}}, {"my_people": 0},
                                   {"max_likes_shown": 0}, {"my_products_each": 0}])
def test_wrong_settings(wrong):
    cfg = load_v2_config(rc.tw.load_final())
    cfg["v2"]["step5d"] = {**cfg["v2"]["step5d"], **wrong}
    with pytest.raises(ValueError, match="step5d"):
        rc.settings_of(cfg)


def test_no_test_window_option_and_exactly_one_mode():
    opts = {o for a in rc.parser()._actions for o in a.option_strings}
    assert opts == {"-h", "--help", "--make-sheets", "--score", "--partial", "--interim", "--artifacts",
                    "--reports"}
    assert rc.CUT == "T1"
    for args in ([], ["--partial"], ["--make-sheets", "--score"]):
        with pytest.raises(SystemExit):
            rc.parser().parse_args(args)
