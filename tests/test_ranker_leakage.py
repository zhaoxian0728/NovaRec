"""Day 7: the as-of rule. Changing events at/after the cutoff must not change any feature."""
import pandas as pd

from novarec.ranking.features import build_ranker_table


def test_features_ignore_events_after_cutoff():
    inter = pd.DataFrame({"user_id": ["u"] * 4, "item_id": ["a", "b", "c", "d"],
                          "ts": [1, 2, 10, 11], "label": 1})
    cands = pd.DataFrame({"user_id": ["u"], "item_id": ["e"], "rank": [1], "tt_score": [0.5]})
    items = pd.DataFrame({"item_id": list("abcde")})
    t1 = build_ranker_table(cands, inter, items, as_of=5)
    inter2 = inter.copy()
    inter2.loc[inter2.ts >= 5, "item_id"] = ["zzz", "yyy"]  # tamper with the future
    t2 = build_ranker_table(cands, inter2, items, as_of=5)
    pd.testing.assert_frame_equal(t1.reset_index(drop=True), t2.reset_index(drop=True))
