"""Day 7-8. XGBoost LambdaMART ranker over the top-100 candidates (CPU is fine)."""


def train_ranker(table, cfg: dict):
    """XGBRanker(objective='rank:ndcg'); rows sorted by user id; qid=user id; 10% user hold-out."""
    raise NotImplementedError("Day 7")


def rerank_candidates(ranker, table):
    raise NotImplementedError("Day 7")
