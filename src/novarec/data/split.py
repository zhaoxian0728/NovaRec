"""Day 2. Leakage-safe chronological split with three global cutoffs T0 < T1 < T2.

train = t < T1 ; val = [T1, T2) ; test = t >= T2 ; ranker label window for val = [T0, T1),
for test = [T1, T2). See docs/04_data_and_split_spec.md.
Validation trains before T1; the final test refits on train+val, so its cutoff is T2.
Cold = item's GLOBAL first_ts (items.parquet) >= cutoff, never "0 interactions in train".
"""
import pandas as pd


def compute_cutoffs(interactions: pd.DataFrame, cfg: dict) -> dict:
    """Return {'T0':..., 'T1':..., 'T2':...} as unix seconds."""
    raise NotImplementedError("Day 2")


def make_windows(interactions: pd.DataFrame, cutoffs: dict) -> dict:
    """Return dict of DataFrames: train, val, test, plus 'train_T0' (t<T0) and 'label_T0_T1' etc."""
    raise NotImplementedError("Day 2")


def item_slices(train: pd.DataFrame, target_items, cfg: dict) -> pd.Series:
    """Map each item -> 'cold' (global first_ts >= cutoff) / 'longtail' (1..5 positives before
    the cutoff) / 'warm' (>5) / 'no_positive_history' (first_ts < cutoff, 0 positives).
    NOTE: needs items.first_ts, so Day 2 must add an `items` argument (see eda.classify_items)."""
    raise NotImplementedError("Day 2")
