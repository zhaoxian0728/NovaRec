"""Day 2: the split must never let the future leak into the past."""
from novarec.data.split import compute_cutoffs


def test_cutoffs_ordered(tiny_interactions=None):
    import pandas as pd
    df = pd.DataFrame({"user_id": list("aabbccdd") * 5, "item_id": list("wxyz") * 10,
                       "ts": range(40), "label": 1})
    from novarec.config import load_config
    c = compute_cutoffs(df, load_config())
    assert c["T0"] < c["T1"] < c["T2"]
