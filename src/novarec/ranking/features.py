"""Day 7. Ranker feature builder.

build_ranker_table(candidates, interactions, items, as_of) -> DataFrame, one row per (user, candidate).
HARD RULE: reads only events with ts < as_of. A unit test asserts this.
Feature groups: see docs/02_architecture.md (retrieval, item, user, user x item).
Do NOT use average_rating / rating_number / review text. Keep NaN for missing; float32.
"""


def build_ranker_table(candidates, interactions, items, as_of: int, labels=None):
    raise NotImplementedError("Day 7")
