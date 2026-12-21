"""Day 1. Stream JSONL -> filtered Parquet.

Outputs (data/interim/):
  interactions.parquet : user_id, item_id(=parent_asin), ts (unix seconds), rating, verified, label
  items.parquet        : item_id, title, features, description, categories, main_category, first_ts
Rules: see docs/04_data_and_split_spec.md. No leakage-prone columns (average_rating, rating_number).
"""
import pandas as pd


def stream_reviews(cfg: dict, limit: int | None = None) -> pd.DataFrame:
    raise NotImplementedError("Day 1")


def stream_meta(cfg: dict) -> pd.DataFrame:
    raise NotImplementedError("Day 1")


def clean_and_filter(interactions: pd.DataFrame, items: pd.DataFrame, cfg: dict):
    """Dedupe (first event per user-item), label positives, filter users >= 3 positives,
    subsample users if too large. Returns (interactions, items)."""
    raise NotImplementedError("Day 1")
