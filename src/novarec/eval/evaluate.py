"""Day 3. One evaluation entry point used by EVERY model (fairness).

evaluate(model_recs, targets, slices, ...) -> table of Recall@100 / NDCG@10 / Recall@10 per slice
(all / warm / longtail / cold) with bootstrap CIs. Users with no target in a slice are skipped there.
"""


def evaluate(recs, targets, slice_of_item, cfg: dict):
    raise NotImplementedError("Day 3")
