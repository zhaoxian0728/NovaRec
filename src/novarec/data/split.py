"""Day 2. Leakage-safe chronological split with three global cutoffs T0 < T1 < T2.

train = t < T1 ; val = [T1, T2) ; test = t >= T2 ; ranker label window for val = [T0, T1),
for test = [T1, T2). See docs/04_data_and_split_spec.md.
"""
import pandas as pd


def compute_cutoffs(interactions: pd.DataFrame, cfg: dict) -> dict:
    """Return {'T0':..., 'T1':..., 'T2':...} as unix seconds."""
    raise NotImplementedError("Day 2")


def make_windows(interactions: pd.DataFrame, cutoffs: dict) -> dict:
    """Return dict of DataFrames: train, val, test, plus 'train_T0' (t<T0) and 'label_T0_T1' etc."""
    raise NotImplementedError("Day 2")


def item_slices(train: pd.DataFrame, target_items, cfg: dict) -> pd.Series:
    """Map each item -> 'cold' (0 train positives) / 'longtail' (1..5) / 'warm' (>5)."""
    raise NotImplementedError("Day 2")
