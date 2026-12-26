"""Version 2, step 5d: do the top 10 lists look relevant to a reader?

Usage:  python scripts/evaluation/relevance_check.py --make-sheets | --score [--partial]
                                     [--interim data/interim] [--artifacts artifacts] [--reports reports/v2]
Reads default.yaml + final.yaml + v2.yaml. --make-sheets also needs the frozen files of step 5c.
CPU only. Nothing is trained, and no AI is called: the AI ratings are made outside this repo.

Plain words
-----------
* Our data only knows reviews, so a good recommendation can count as a miss. Here an AI and a person read
  what someone liked and rate the products of the top 10: relevant, partly or not.
* blind = the top 10s of the three systems are put together and shuffled, so that nobody who rates can
  see which system chose a product. Only secret_key.csv knows it.
* kappa = how much two raters agree beyond chance: 1 = always, 0 = no better than chance.

--make-sheets: writes the sheets, once. Finished ratings are never overwritten.
--score:       reads my_ratings.csv and ai_ratings.csv and compares the systems. It needs no other data.
               After the result was saved, it runs again only with exactly the same rating files.
--partial:     only with --score. The person rated only a part of my_ratings.csv. The agreement uses only the
               rated rows, and the result says so. An empty rating is never filled in and never counts as
               "not". ai_ratings.csv must still be complete, and all other checks stay the same.
The rules (decide) and the settings (v2.step5d) were fixed before anyone saw a rating. This step is extra
information: it cannot change the decision of step 5c.

Outputs: in {artifacts}/v2/step5d/ ai_sheet.jsonl, my_ratings.csv, rating_guide.md, secret_key.csv,
sheets.json (by --make-sheets) and relevance.json (by --score), and {reports}/relevance.csv.
Validation window only: no review from T1 on is loaded, and the correct products are never read.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from novarec.eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from novarec.eval.evaluate import UNSTABLE_BELOW
from novarec.models.popularity import load_cutoffs, load_item_index
from novarec.ranking.features import _path
from novarec.v2_config import V2_YAML, load_v2_config
from scripts.evaluation import confirm_version_2 as cf
from scripts.evaluation import final_test as ft
from scripts.retrieval import train_windows as tw
from scripts.serving.export_serving import item_ids_of, items_meta_table

OLD, NEW, POPULAR, SYSTEMS, CUT = cf.OLD, cf.NEW, cf.POPULAR, cf.SYSTEMS, cf.CUT
PAIRS = [(NEW, OLD), (NEW, POPULAR), (OLD, POPULAR)]     # the first one is the main difference
LABELS = ["relevant", "partly", "not"]
SHORT = {x[0]: x for x in LABELS}                        # r, p, n: only in my own file
AI_SHEET, MINE, GUIDE, KEY = "ai_sheet.jsonl", "my_ratings.csv", "rating_guide.md", "secret_key.csv"
AI, SHEETS, RESULT = "ai_ratings.csv", "sheets.json", "relevance.json"
MY_COLUMNS = ["row_id", "liked_products", "product", "category", "my_rating"]
NO_LIKES = "(no liked product to show)"
MAX_PROBLEMS = 20                                        # shown at once
USABLE = "the AI ratings can be used"
NOT_RELIABLE = "the AI and I do not agree enough, so the AI result is not reliable"
PARTIAL_NOTE = (                                         # printed and saved with a partial check
    "Partial check: one person, who is not an expert and is not sure that every rating is right, rated "
    "{rated} of the {planned} planned products, from {people} people. The other rows are empty and were not "
    "used. This was decided on 2026-12-26, before any result was seen. With so few products, kappa itself is "
    "uncertain. The AI that rated also helped to plan version 2, so it is not an independent judge.")
stop = cf.stop

GUIDE_TEXT = """\
Read what the person liked. Then rate each product on its own.

relevant: a clear fit. It serves the same sport, activity or need as at least one liked product, and it is a sensible next thing to want: something used together with it, another product of that kind, or a refill.
partly: a weak fit. Only the broad area is the same, or it is a general product that suits almost anyone, or it seems to be the wrong version (other team, size or model), or it is a near copy of something people need only once.
not: no visible connection to anything the person liked.

Judge only the connection to the liked products. Do not reward a product because it is popular, cheap or good. If you are unsure between two ratings, choose the lower one.
"""


def settings_of(cfg: dict) -> dict:
    """Every setting that can change a sheet or a number. They are fixed when the sheets are made."""
    s, e = cfg["v2"]["step5d"], cfg["eval"]
    if list(s["points"]) != LABELS:
        raise ValueError(f"v2.step5d.points must hold {', '.join(LABELS)}, in this order")
    if min(s["max_likes_shown"], s["my_people"], s["my_products_each"]) < 1:
        raise ValueError("v2.step5d: max_likes_shown, my_people and my_products_each must be at least 1")
    return {"step5d": s, "seed": cfg["seed"], "k": e["k_rank"],
            "bootstrap_samples": e["bootstrap_samples"], "ci_level": e["ci_level"]}


# ---------------------------------------------------------------------- make: load
def check_step_5c(interim, art: Path, folder: Path) -> dict:
    """{name: path} of the step 5c files and the data behind them, if they are still the same.

    configs/ is not compared: v2.yaml got the settings of this step after step 5c was finished."""
    if not (folder / "confirmation.json").exists():
        stop(f"{folder / 'confirmation.json'} not found. Finish step 5c first.")
    try:
        man = json.loads((folder / "manifest.json").read_text())
        old = {**man["record_only"], **man["must_match"]}
    except (OSError, ValueError, KeyError, TypeError) as e:
        stop(f"{folder / 'manifest.json'} is missing or unreadable ({e!r}).")
    files = {**cf.must_match_files(interim, art, folder, {}),
             "relevance_people.json": folder / "relevance_people.json",
             "features/item_index.json": art / "features" / "item_index.json"}
    bad = [name for name, p in files.items() if not p.is_file() or ft.sha256(p) != old.get(name)]
    if bad:
        stop(f"these files are missing or changed after step 5c: {', '.join(bad)}. No sheet was made.")
    print(f"The {len(files)} files of step 5c and its data are unchanged.")
    return files


def newest_likes(path: Path, users: list, cutoff: float, item_index: dict, n: int) -> dict:
    """{user: item ids of the newest likes before the cutoff, newest first, at most n}.

    The filter works while reading, so later reviews are never loaded. Same time: larger item id first,
    as everywhere in this project. Only products with metadata have a place in item_index."""
    t = pd.read_parquet(path, columns=["user_id", "item_id", "ts", "label"],
                        filters=[("ts", "<", cutoff), ("label", "==", 1), ("user_id", "in", users)])
    t = t[t["item_id"].isin(item_index)].sort_values(["ts", "item_id"], ascending=False)
    likes = t.groupby("user_id")["item_id"].agg(lambda x: list(x[:n])).to_dict()
    return {u: likes.get(u, []) for u in users}


def product_texts(items: pd.DataFrame, ids: set) -> dict:
    """{item id: {"title", "category"}}, on one line each. All that a rater sees of a product."""
    items = items[items["item_id"].isin(ids)]
    titles = items_meta_table(items, items["item_id"].to_numpy())["title"]
    return {i: {"title": " ".join(t.split()) or "(no title)",
                "category": " ".join(" > ".join(_path(c)).split()) or "(no category)"}
            for i, t, c in zip(items["item_id"], titles, items["categories"])}


# ---------------------------------------------------------------------- make: sheets
def make_rows(tops: dict, item_ids: np.ndarray, is_new: np.ndarray, seed: int) -> list[dict]:
    """The secret key: one row per person and product, shuffled for each person.

    tops: {system: positions of the top k, one row per person}. The row ids are given after the shuffle,
    so they say nothing about a rank. rank_* is empty if the system does not show the product."""
    rng, rows = np.random.default_rng(seed), []
    for j in range(len(tops[OLD])):
        ranks = {name: {int(i): r for r, i in enumerate(top[j], 1)} for name, top in tops.items()}
        products = np.array(sorted(set().union(*ranks.values())))
        for n, i in enumerate(rng.permutation(products), 1):
            rows.append({"row_id": f"p{j + 1:03d}_{n:02d}", "item_id": item_ids[i],
                         **{f"rank_{name}": ranks[name].get(int(i), "") for name in tops},
                         "brand_new": int(is_new[i])})
    return rows


def make_ai_sheet(rows: list[dict], likes: list[list], texts: dict) -> list[dict]:
    """One entry per person: the likes and the products, without a user id, an item id or a system."""
    sheet = [{"person": f"p{j:03d}", "products": [],
              "likes": [texts[i] for i in mine] or [{"title": NO_LIKES, "category": ""}]}
             for j, mine in enumerate(likes, 1)]
    for r in rows:
        person = sheet[int(r["row_id"][1:].split("_")[0]) - 1]
        person["products"].append({"row_id": r["row_id"], **texts[r["item_id"]]})
    return [{x: p[x] for x in ("person", "likes", "products")} for p in sheet]


def draw_my_rows(sheet: list[dict], n_people: int, n_each: int, seed: int) -> list[str]:
    """The row ids that I rate, in the order of the sheet."""
    if len(sheet) < n_people or min(len(p["products"]) for p in sheet) < n_each:
        stop(f"cannot draw {n_people} people with {n_each} products each. No sheet was made.")
    rng = np.random.default_rng(seed)
    return [sheet[j]["products"][i]["row_id"]
            for j in sorted(rng.choice(len(sheet), n_people, replace=False))
            for i in sorted(rng.choice(len(sheet[j]["products"]), n_each, replace=False))]


def excel_text(text: str) -> str:
    """Excel would turn =..., +..., -..., @... or 1/2 into a formula or a date. Quotation marks stop that."""
    return f'"{text}"' if text[0] in "=+-@" or not re.search("[A-Za-z]", text) else text


def my_table(sheet: list[dict], row_ids: list) -> list[dict]:
    """The rows of my_ratings.csv, with an empty rating."""
    wanted, rows = set(row_ids), []
    for p in sheet:
        liked = " || ".join(f"{n}) {x['title']}" + (f" [{x['category']}]" if x["category"] else "")
                            for n, x in enumerate(p["likes"], 1))
        liked = NO_LIKES if p["likes"][0]["title"] == NO_LIKES else liked
        rows += [dict(zip(MY_COLUMNS, (x["row_id"], liked, excel_text(x["title"]),
                                       excel_text(x["category"]), "")))
                 for x in p["products"] if x["row_id"] in wanted]
    return rows


def plain(text: str) -> str:
    """Text for comparing. Excel can change special characters, quotes and spaces when it saves a file."""
    return re.sub("[?'\"`\x7f-\U0010ffff]+", "?", " ".join(text.split()))


def my_sheet_hash(rows: list[dict]) -> str:
    """Hash of all columns except my_rating. The order of the rows does not matter."""
    return ft.text_hash(sorted([plain(r[c]) for c in MY_COLUMNS[:-1]] for r in rows))


def csv_bytes(rows: list[dict], bom: bool = False) -> bytes:
    """bom: the mark that tells Excel on Windows that the file is UTF-8."""
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf-8-sig" if bom else "utf-8")


def make_sheets(interim: str, artifacts: str, cfg: dict | None = None, final_path=tw.FINAL_YAML,
                v2_path=V2_YAML, commit: str | None = None) -> dict:
    """Write the sheets for the raters, once. commit: skips git (toy tests only)."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    settings, art = settings_of(cfg), Path(artifacts)
    s, seed, k = settings["step5d"], settings["seed"], settings["k"]
    v2_dir = art / cfg["v2"]["artifacts_subdir"]
    out_dir = v2_dir / "step5d"
    there = [x for x in (AI_SHEET, MINE, GUIDE, KEY, SHEETS, RESULT) if (out_dir / x).exists()]
    if there:
        stop(f"{out_dir} already holds {', '.join(there)}. Nothing was changed, so finished ratings stay "
             f"as they are." + ("" if SHEETS in there else f" {SHEETS} is missing, so an earlier run did "
                                "not finish. If nothing was rated yet, delete these files by hand."))
    commit = ft.resolve_commit(commit)
    print(f"=== MAKE THE SHEETS (commit {commit}) ===")
    files = check_step_5c(interim, art, v2_dir / "step5c")

    everyone = json.loads(files["people.json"].read_text())
    users = json.loads(files["relevance_people.json"].read_text())["user_ids"]
    place = {u: j for j, u in enumerate(everyone)}
    if len(set(users)) != len(users) or not set(users) <= set(place):
        stop("relevance_people.json does not hold people of the check group.")
    pick = [place[u] for u in users]
    tops = {name: cf.read_list(files[f"top100_{name}.npz"], everyone)[pick, :k] for name in SYSTEMS}
    if any(t.shape[1] < k or (t < 0).any() or any(len(set(r)) < k for r in t) for t in tops.values()):
        stop(f"a top {k} does not hold {k} different products. No sheet was made.")

    index = load_item_index(files["features/item_index.json"])
    cutoff, item_ids = load_cutoffs(files["cutoffs.json"])[CUT], item_ids_of(index)
    items = pd.read_parquet(files["items.parquet"],
                            columns=["item_id", "title", "categories", "first_ts"])
    is_new = items.set_index("item_id")["first_ts"].reindex(item_ids).to_numpy() >= cutoff
    found = newest_likes(files["interactions.parquet"], users, cutoff, index, s["max_likes_shown"])
    likes = [found[u] for u in users]
    rows = make_rows(tops, item_ids, is_new, seed)
    texts = product_texts(items, {r["item_id"] for r in rows}.union(*likes))
    sheet = make_ai_sheet(rows, likes, texts)
    my_rows = draw_my_rows(sheet, s["my_people"], s["my_products_each"], seed)
    mine = my_table(sheet, my_rows)

    ai_text = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in sheet)
    content = {AI_SHEET: ai_text.encode(), MINE: csv_bytes(mine, bom=True), GUIDE: GUIDE_TEXT.encode(),
               KEY: csv_bytes(rows)}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, x in content.items():
        (out_dir / name).write_bytes(x)
    hashes = {name: ft.sha256(out_dir / name) for name in (AI_SHEET, GUIDE, KEY)}
    info = {"git_commit": commit, "window": cf.WINDOW, "settings": settings,
            "hashes": {**hashes, MINE: my_sheet_hash(mine)}, "my_row_ids": my_rows}
    (out_dir / SHEETS).write_text(json.dumps(info, indent=2))        # the last file: --score needs it

    counts = {"products": len(rows), "few_likes": sum(len(x) < s["max_likes_shown"] for x in likes),
              "no_likes": sum(not x for x in likes), "characters": len(ai_text)}
    print("\n" + "\n".join(f"Saved {out_dir / name}" for name in (*content, SHEETS)))
    print(f"\nPeople: {len(users):,}. Products to rate in {AI_SHEET}: {counts['products']:,}, and in {MINE}: "
          f"{len(mine):,}.\nPeople with fewer than {s['max_likes_shown']} likes to show: "
          f"{counts['few_likes']:,}. Of these, people with no like to show: {counts['no_likes']:,}.\n"
          f"Size of {AI_SHEET}: {counts['characters']:,} characters.\n\n"
          f"Nobody who rates may open {KEY}.")
    return {"rows": rows, "sheet": sheet, "mine": mine, "counts": counts, "info": info}


# ---------------------------------------------------------------------- score: read the files
def read_sheets(folder: Path, settings: dict) -> tuple[dict, list, list]:
    """(sheets.json, the secret key, the AI sheet), if they are the ones that --make-sheets wrote."""
    if not (folder / SHEETS).exists():
        stop(f"{folder / SHEETS} not found. Run --make-sheets first.")
    try:
        info = json.loads((folder / SHEETS).read_text())
        old, made_with, _ = info["hashes"], info["settings"], info["my_row_ids"]
    except (ValueError, KeyError, TypeError) as e:
        stop(f"{folder / SHEETS} is unreadable ({e!r}).")
    bad = [name for name in (AI_SHEET, GUIDE, KEY)
           if not (folder / name).is_file() or ft.sha256(folder / name) != old.get(name)]
    if bad:
        stop(f"these sheets are missing or changed after --make-sheets: {', '.join(bad)}.")
    if made_with != settings:
        stop("the settings changed after the sheets were made. They were fixed before anyone saw a rating.")
    with open(folder / KEY, encoding="utf-8", newline="") as f:
        key = list(csv.DictReader(f))
    lines = (folder / AI_SHEET).read_text(encoding="utf-8").split("\n")
    return info, key, [json.loads(x) for x in lines if x]


def check_same_ratings(folder: Path, hashes: dict) -> bool:
    """True if there is already a result for these rating files. Stops if a rating file changed since."""
    if not (folder / RESULT).exists():
        return False
    try:
        old = json.loads((folder / RESULT).read_text())["rating_files"]
    except (ValueError, KeyError, TypeError) as e:
        stop(f"{folder / RESULT} is unreadable ({e!r}).")
    changed = [name for name in (MINE, AI) if hashes[name] != old.get(name)]
    if changed:
        stop(f"{' and '.join(changed)} changed after the result was saved in {RESULT}. Ratings may not be "
             f"changed after the result was seen. Put back the files that gave the result.")
    return True


def read_csv_rows(path: Path, columns: list[str]) -> tuple[list[dict], list[str]]:
    """(rows, problems). Accepts a comma or a semicolon, and UTF-8 with or without a byte order mark."""
    if not path.is_file():
        return [], ["the file is missing"]
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:                           # Excel's older "CSV" format on Windows
        text = raw.decode("cp1252", errors="replace")
    first = text.split("\n", 1)[0]
    lines = csv.reader(io.StringIO(text, newline=""), delimiter=";" if first.count(";") > first.count(",")
                       else ",")
    head = [x.strip().lower() for x in next(lines, [])]
    if any(head.count(c) != 1 for c in columns):
        return [], [f"the first line must hold each of these columns once: {', '.join(columns)}"]
    rows, problems = [], []
    for cells in lines:
        if not any(x.strip() for x in cells):            # Excel can add empty lines at the end
            continue
        row = {c: x.strip() for c, x in zip(head, cells)}
        rows.append({c: row.get(c, "") for c in columns})
        if any(x.strip() for x in cells[len(head):]):
            problems.append(f"{rows[-1]['row_id'] or f'line {lines.line_num}'}: more cells than columns (text "
                            f"with a comma or semicolon needs quotation marks)")
    return rows, problems


def read_ratings(rows: list[dict], column: str, expected: list[str], short: bool,
                 allow_empty: bool = False) -> tuple[dict, list[str]]:
    """({row id: rating}, problems). A rating is never guessed. short: r, p and n are allowed too.

    allow_empty: a row without a rating is no problem. It is left out of the ratings."""
    allowed = {x: x for x in LABELS} | (SHORT if short else {})
    known, ratings, seen, problems = set(expected), {}, set(), []
    for r in rows:
        i, value = r["row_id"], r[column]
        if i not in known:
            problems.append(f"{i or '(empty row_id)'}: this row_id is not in the sheet")
        elif i in seen:
            problems.append(f"{i}: rated more than once")
        elif not value:
            if not allow_empty:
                problems.append(f"{i}: the rating is missing")
        elif value.lower() not in allowed:
            problems.append(f"{i}: unknown rating \"{value}\"")
        else:
            ratings[i] = allowed[value.lower()]
        seen.add(i)
    return ratings, problems + [f"{i}: this row is missing" for i in expected if i not in seen]


def changed_rows(rows: list[dict], original: list[dict], saved_hash: str) -> list[str]:
    """Problems for the rows of my sheet whose text is not the original one."""
    if my_sheet_hash(rows) == saved_hash:
        return []
    old = {r["row_id"]: r for r in original}
    return [f"{r['row_id']}: the text in {' and '.join(bad)} changed" for r in rows if r["row_id"] in old
            and (bad := [c for c in MY_COLUMNS[1:-1] if plain(r[c]) != plain(old[r["row_id"]][c])])]


def load_ratings(folder: Path, info: dict, key: list, sheet: list, partial: bool = False) -> tuple[dict, dict]:
    """(my ratings, the AI ratings). Checks both files completely, then stops with all problems at once.

    partial: my file may have empty ratings, but not only empty ones. The AI file must be complete."""
    mine, my_bad = read_csv_rows(folder / MINE, MY_COLUMNS)
    ai, ai_bad = read_csv_rows(folder / AI, ["row_id", "rating", "reason"])
    my_ids, out = info["my_row_ids"], []
    for name, rows, bad, column, ids in ((MINE, mine, my_bad, "my_rating", my_ids),
                                         (AI, ai, ai_bad, "rating", [r["row_id"] for r in key])):
        if rows or not bad:                              # else the file or its first line is wrong
            ratings, more = read_ratings(rows, column, ids, short=name == MINE,
                                         allow_empty=partial and name == MINE)
            bad += more
            if name == MINE:
                bad += changed_rows(rows, my_table(sheet, my_ids), info["hashes"][MINE])
                if not bad and my_sheet_hash(rows) != info["hashes"][MINE]:
                    bad.append("the sheet changed after --make-sheets")
            out.append(ratings)
    problems = [f"{name}, {x}" for name, bad in ((MINE, my_bad), (AI, ai_bad)) for x in bad]
    if problems:
        more = len(problems) - MAX_PROBLEMS
        stop(f"the ratings have problems ({MINE}: {len(my_bad):,}, {AI}: {len(ai_bad):,}). Nothing was "
             f"scored.\n  " + "\n  ".join(problems[:MAX_PROBLEMS])
             + (f"\n  ... and {more:,} more" if more > 0 else ""))
    if partial and not out[0]:
        stop(f"no product in {MINE} is rated, so the agreement cannot be calculated. Nothing was scored.")
    if partial and len(out[0]) == len(my_ids):
        stop(f"every product in {MINE} is rated, so this is not a partial check. Use --score without "
             f"--partial. Nothing was scored.")
    return out[0], out[1]


# ---------------------------------------------------------------------- score: numbers
def agreement(mine: dict, ai: dict, points: dict) -> dict:
    """How well the AI agrees with me, on the products that we both rated."""
    ids = list(mine)
    me, other = [mine[i] for i in ids], [ai[i] for i in ids]
    with warnings.catch_warnings(), np.errstate(all="ignore"):       # 0 / 0 if there is only one rating
        warnings.simplefilter("ignore")
        kappa = float(cohen_kappa_score(me, other, labels=LABELS, weights="linear"))
    return {"n": len(ids), "same": float(np.mean([a == b for a, b in zip(me, other)])),
            "kappa": kappa if np.isfinite(kappa) else None,
            "table": confusion_matrix(me, other, labels=LABELS),     # rows = me, columns = the AI
            "my_points": float(np.mean([points[x] for x in me])),
            "ai_points": float(np.mean([points[x] for x in other]))}


def rated_table(key: list, ai: dict, points: dict) -> pd.DataFrame:
    """The secret key with the AI ratings: one row per person and product. shown_{system}: True or False."""
    t = pd.DataFrame(key)
    t["person"], t["rating"] = t["row_id"].str.split("_").str[0], t["row_id"].map(ai)
    t["points"], t["brand_new"] = t["rating"].map(points), t["brand_new"] == "1"
    for name in SYSTEMS:
        t[f"shown_{name}"] = t[f"rank_{name}"] != ""
    return t


def result_table(t: pd.DataFrame, agree: dict, n_my_people: int, settings: dict) -> pd.DataFrame:
    """Every number of this step, one per row."""
    boot = {"n": settings["bootstrap_samples"], "level": settings["ci_level"], "seed": settings["seed"]}
    people, rows = t["person"].nunique(), []

    def add(part, metric, value, n_people, n_products, system="", against="", ci=(np.nan, np.nan)):
        rows.append({"part": part, "system": system, "against": against, "metric": metric, "value": value,
                     "ci_lo": ci[0], "ci_hi": ci[1], "n_people": n_people, "n_products": n_products,
                     "unstable": n_people < UNSTABLE_BELOW})

    def average(part, metric, rated, **kw):
        add(part, metric, rated["points"].mean(), rated["person"].nunique(), len(rated), **kw)

    for metric, x in (("same_rating", agree["same"]), ("kappa", agree["kappa"]),
                      ("ai_points", agree["ai_points"]), ("my_points", agree["my_points"])):
        add("agreement", metric, np.nan if x is None else x, n_my_people, agree["n"])
    for i, a in enumerate(LABELS):
        for j, b in enumerate(LABELS):
            add("agreement_table", f"me_{a}_ai_{b}", int(agree["table"][i, j]), n_my_people, agree["n"])

    shown = {name: t[t[f"shown_{name}"]] for name in SYSTEMS}
    each = {name: x.groupby("person")["points"].mean() for name, x in shown.items()}     # same people order
    for name, x in shown.items():
        mean, *ci = bootstrap_ci(each[name].to_numpy(), **boot)
        add("score", "points", mean, people, len(x), system=name, ci=ci)
    for a, b in PAIRS:
        mean, *ci = paired_bootstrap_diff(each[a].to_numpy(), each[b].to_numpy(), **boot)
        add("difference", "points", mean, people, len(shown[a]), system=a, against=b, ci=ci)
    for name, x in shown.items():
        for label in LABELS:
            add("share", label, (x["rating"] == label).mean(), people, len(x), system=name)

    new, old = t[f"shown_{NEW}"], t[f"shown_{OLD}"]
    for metric, mask in ((f"only_{NEW}", new & ~old), (f"only_{OLD}", old & ~new), ("both", new & old)):
        average("shown_by", metric, t[mask])
    for name, x in shown.items():
        average("brand_new", "brand_new", x[x["brand_new"]], system=name)
        average("brand_new", "other", x[~x["brand_new"]], system=name)
    return pd.DataFrame(rows)


def decide(kappa: float | None, lo: float, hi: float, min_agreement: float) -> tuple[str, str]:
    """(can the AI ratings be used?, the main difference). The rules were fixed before any rating."""
    usable = kappa is not None and kappa >= min_agreement
    main = "clearly higher" if lo > 0 else "clearly lower" if hi < 0 else "not clear"
    return USABLE if usable else NOT_RELIABLE, main


# ---------------------------------------------------------------------- score: print
def number_ci(r, sign: str = "") -> str:
    return f"{r.value:{sign}.3f} [{r.ci_lo:{sign}.3f}, {r.ci_hi:{sign}.3f}]"


def print_agreement(agree: dict, trust: str, min_agreement: float) -> None:
    kappa = "cannot be calculated" if agree["kappa"] is None else f"{agree['kappa']:.3f}"
    print(f"\n=== 1. Can we trust the AI? The {agree['n']:,} products that we both rated ===")
    print(f"Kappa (1 = always agree, 0 = no better than chance): {kappa}. At least {min_agreement:g} is needed."
          f"\nThe same rating: {agree['same']:.1%}. Average points: the AI {agree['ai_points']:.3f}, me "
          f"{agree['my_points']:.3f}.\nNumber of products (rows = me, columns = the AI):")
    print(pd.DataFrame(agree["table"], [f"me: {x}" for x in LABELS], [f"AI: {x}" for x in LABELS]).to_string())
    print(f"Conclusion: {trust}.")


def print_results(table: pd.DataFrame, k: int, points: dict) -> None:
    part = {name: x for name, x in table.groupby("part")}
    share = part["share"].pivot(index="system", columns="metric", values="value")
    print(f"\n=== 2. Main result, from the AI ratings: average points of a top {k} [95% CI] ===\n"
          + ", ".join(f"{x} = {p:g}" for x, p in points.items()))
    print(pd.DataFrame([{"system": r.system, "points": number_ci(r),
                         **{x: f"{share.loc[r.system, x]:.1%}" for x in LABELS}}
                        for r in part["score"].itertuples()]).to_string(index=False))
    print("Paired differences [95% CI], the main one first:")
    for r in part["difference"].itertuples():
        print(f"  {r.system} minus {r.against}: {number_ci(r, '+')}")
    if part["score"]["unstable"].any():
        print(f"UNSTABLE: fewer than {UNSTABLE_BELOW:,} people, so the numbers can move a lot by chance.")

    def show(x):
        for r in x.itertuples():
            value = "no such product" if np.isnan(r.value) else f"{r.value:.3f}"
            print(f"  {r.system + ' ' if r.system else ''}{r.metric}: {value} ({r.n_products:,} products)")
    print("\n=== 3. Extra tables, from the AI ratings: average points, information only ===\n"
          "Products that only one of the two versions shows, or both:")
    show(part["shown_by"])
    print("Brand-new products and all other products:")
    show(part["brand_new"])


def print_summary(trust: str, main: str, table: pd.DataFrame, agree: dict, people: int, note: str = "") -> None:
    r = next(table[table["part"] == "difference"].itertuples())
    kappa = "cannot be calculated" if agree["kappa"] is None else f"is {agree['kappa']:.3f}"
    print("\n=== Summary in plain words ===\n" + (f"- {note}\n" if note else "") + f"- Kappa {kappa}: {trust}.\n"
          f"- The difference in points, {NEW} minus {OLD}, is {main}: {number_ci(r, '+')}."
          + ("" if trust == USABLE else " Do not rely on it, because of the line above.") + "\n"
          "- This is extra information. It does not change the decision of step 5c.\n"
          "- The raters see only titles and categories, so they may favour version 2, because it picks "
          "products by similar text.\n"
          "- \"Relevant\" means that it makes sense to a reader, not that the person would buy it.\n"
          f"- {people:,} people is a small group, and I rated only {agree['n']:,} products.")


def score(artifacts: str, reports: str | None = None, cfg: dict | None = None, final_path=tw.FINAL_YAML,
          v2_path=V2_YAML, commit: str | None = None, partial: bool = False) -> dict:
    """Compare the systems with the finished ratings. Reads only the folder of this step.

    partial: I rated only a part of my sheet. Only the agreement changes: it uses the rows that I rated."""
    cfg = load_v2_config(tw.load_final(final_path, cfg), v2_path)
    v2, settings = cfg["v2"], settings_of(cfg)
    s, folder = settings["step5d"], Path(artifacts) / v2["artifacts_subdir"] / "step5d"
    out_reports = Path(reports or v2["reports_dir"])
    info, key, sheet = read_sheets(folder, settings)
    hashes = {name: ft.sha256(folder / name) if (folder / name).is_file() else None for name in (MINE, AI)}
    again = check_same_ratings(folder, hashes)
    mine, ai = load_ratings(folder, info, key, sheet, partial)
    commit = ft.resolve_commit(commit)

    agree = agreement(mine, ai, s["points"])
    rated = rated_table(key, ai, s["points"])
    n_my_people = len({i.split("_")[0] for i in mine})
    table = result_table(rated, agree, n_my_people, settings)
    diff = next(table[table["part"] == "difference"].itertuples())
    trust, main = decide(agree["kappa"], diff.ci_lo, diff.ci_hi, s["min_agreement"])
    result = {"ai_ratings": trust, "main_difference": main, "kappa": agree["kappa"],
              "difference": {"system": NEW, "against": OLD, "value": diff.value, "ci_lo": diff.ci_lo,
                             "ci_hi": diff.ci_hi},
              "window": cf.WINDOW, "n_people": len(sheet), "n_my_products": agree["n"], "settings": settings,
              "rating_files": hashes, "sheets_commit": info["git_commit"], "git_commit": commit,
              "mode": "partial" if partial else "complete"}
    note, planned = "", len(info["my_row_ids"])
    if partial:
        note = PARTIAL_NOTE.format(rated=agree["n"], planned=planned, people=n_my_people)
        result |= {"n_my_products_planned": planned, "note": note}

    # Saved before anything is printed: whoever has seen the result cannot change a rating any more.
    out_reports.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_reports / "relevance.csv", index=False)
    if again:
        result = json.loads((folder / RESULT).read_text())
    else:
        (folder / RESULT).write_text(json.dumps(result, indent=2))

    if note:
        print(note + "\n")                               # before the first number
    print(f"=== SCORE THE RATINGS of {len(sheet):,} people ({len(ai):,} products) ===\n"
          + (f"{AI} is complete, {MINE} is only partly filled in." if partial
             else "Both rating files are complete.")
          + (f" They are the same as in {RESULT}." if again else ""))
    print_agreement(agree, trust, s["min_agreement"])
    print_results(table, settings["k"], s["points"])
    print_summary(trust, main, table, agree, len(sheet), note)
    print(f"\nSaved {out_reports / 'relevance.csv'}\n{'Kept' if again else 'Saved'} {folder / RESULT}")
    return {"table": table, "result": result, "agreement": agree, "rated": rated}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Do the top 10 lists look relevant to a reader? (step 5d)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--make-sheets", action="store_true", help="write the sheets for the raters, once")
    g.add_argument("--score", action="store_true", help="compare the systems with the finished ratings")
    ap.add_argument("--partial", action="store_true",
                    help="only with --score: my_ratings.csv may have empty ratings, and the result says so")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default=None, help="default: v2.reports_dir in configs/v2.yaml")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = parser()
    a = ap.parse_args(argv)
    if a.make_sheets and a.partial:
        ap.error("--partial works only with --score")
    if a.make_sheets:
        make_sheets(a.interim, a.artifacts)
    else:
        score(a.artifacts, a.reports, partial=a.partial)


if __name__ == "__main__":
    main()
