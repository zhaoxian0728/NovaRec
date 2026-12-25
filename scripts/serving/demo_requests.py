"""Call a RUNNING NovaRec API and print the answers in a readable way.

Start the server first (repo root, Windows):
    .venv\\Scripts\\python.exe -m uvicorn novarec.serve.api:app
then, in a second terminal:
    .venv\\Scripts\\python.exe scripts\\serving\\demo_requests.py

It calls /health, /info, /demo_users, then /history and /recommend for the first demo user,
and /similar for that user's first recommendation. It only reads; nothing is changed.
"""
from __future__ import annotations

import argparse
import sys

import requests

START = r".venv\Scripts\python.exe -m uvicorn novarec.serve.api:app"


def _cut(s, n: int) -> str:
    s = "(no title)" if not s else str(s)
    return s if len(s) <= n else s[:n - 3] + "..."


def _get(base: str, path: str, **params) -> dict:
    r = requests.get(base + path, params=params, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"GET {path} -> {r.status_code}: {r.json().get('detail', r.text)}")
    return r.json()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="where the API runs")
    ap.add_argument("--k", type=int, default=10, help="how many recommendations (1-50)")
    args = ap.parse_args(argv)
    base = args.url.rstrip("/")
    try:
        print(f"/health: {_get(base, '/health')}")
    except requests.ConnectionError:
        print(f"The API is not running at {base}.\nStart it from the repo root with:\n  {START}\n"
              f"wait for 'Application startup complete', then run this script again.")
        return 1

    info = _get(base, "/info")
    if not info["loaded"]:
        print(f"The API runs, but the serving files are not loaded:\n  {info['message']}")
        return 1
    print(f"/info: {info['catalog_size']:,} catalog items, {info['n_users']:,} known users, "
          f"T2 = {info['t2_date']}, mmr_lambda = {info['mmr_lambda']}, "
          f"use_rules = {info['use_rules']}")

    try:
        user = _get(base, "/demo_users", n=1)["users"][0]
    except IndexError:
        print("The serving folder has no demo (parity) users.")
        return 1
    print(f"\nDemo user: {user}")

    h = _get(base, "/history", user_id=user, limit=10)
    print(f"\nLiked before T2 ({h['total']} items, not in time order; first {len(h['items'])}):")
    for it in h["items"]:
        print(f"  - {_cut(it['title'], 70):70}  [{it['category'] or '-'}]")

    rec = _get(base, "/recommend", user_id=user, k=args.k)
    print(f"\nTop {rec['k']} recommendations:")
    print(f"  {'#':>2}  {'item_id':10}  {'cold':4}  {'tt':>6}  {'ranker':>7}  title [category]")
    for it in rec["items"]:
        tt = "-" if it["tt_score"] is None else f"{it['tt_score']:.3f}"
        rs = "-" if it["ranker_score"] is None else f"{it['ranker_score']:.3f}"
        print(f"  {it['position']:>2}  {it['item_id']:10}  {'yes' if it['is_cold'] else '':4}  "
              f"{tt:>6}  {rs:>7}  {_cut(it['title'], 50)} [{it['category'] or '-'}]")
    t = rec["timings_ms"]
    print(f"  timings (ms): retrieval {t['retrieval']}, rank {t['rank']}, "
          f"rerank {t['rerank']}, total {t['total']}")

    if not rec["items"]:
        print("\nNo recommendations, so no similar items to show.")
        return 0
    first = rec["items"][0]
    sim = _get(base, "/similar", item_id=first["item_id"], k=5)
    print(f"\nItems similar to #1 ({first['item_id']}: {_cut(first['title'], 60)}),"
          f" by model similarity:")
    for it in sim["items"]:
        score = "-" if it["score"] is None else f"{it['score']:.3f}"
        print(f"  {score:>6}  {it['item_id']:10}  {_cut(it['title'], 60)} "
              f"[{it['category'] or '-'}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
