"""Two ranker clues from the language model text vectors (version 2, step 3b).

Plain words
-----------
* text vector = numbers that describe what a product's text means (data/text_embeddings.py).
* as_of = the cutoff of the window. Only likes (label 1) with ts < as_of count.
* embed_cos = how close the product is to the average of the products the person liked. The same as
  content_cos, but with the new vectors.
* embed_last_cos = how close it is to the person's newest like. The same as last_item_cos, but with the
  new vectors.

Both clues are made by the functions behind the two old columns, so ties and missing values (NaN) are
handled in the same way. A product without text gets 0 in embed_cos and NaN in embed_last_cos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from novarec.data import split
from novarec.models.content_knn import ContentKNN
from novarec.ranking.features import build_ranker_table

# The two clues, in the order features() returns them.
EMBED_COLS = ("embed_cos", "embed_last_cos")


class TextClues:
    """The new text vectors as of one cutoff. `knn` is the simple text model that recommends with them."""

    def __init__(self, vectors: np.ndarray, train, items, *, cutoffs: dict, window: str,
                 item_index: dict, **kw):
        """vectors: [n_items, d], rows in item_index order with length 1 (or all 0 = no text).
        window: "T0", "T1" or "T2"; as_of = cutoffs[window]."""
        self.vectors, self.item_index, self.as_of = vectors, item_index, cutoffs[window]
        self.likes = split.user_history(train, self.as_of)
        self.items = items[["item_id"]]                  # the clues need no other product data
        self.knn = ContentKNN().fit(train, items, cutoffs=cutoffs, window=window,
                                    item_index=item_index, content=vectors)

    def features(self, user_ids, item_ids) -> pd.DataFrame:
        """The two clues for each (user_ids[j], item_ids[j]); float32, same order, NaN = unknown."""
        pairs = pd.DataFrame({"user_id": np.asarray(user_ids, dtype=object),
                              "item_id": np.asarray(item_ids, dtype=object)})
        out = np.full((len(pairs), len(EMBED_COLS)), np.nan, dtype=np.float32)
        if len(pairs):
            # score_items wants one row per person, so put each person's products side by side.
            person, people = pd.factorize(pairs["user_id"])
            place = pairs.groupby(person).cumcount().to_numpy()
            table = np.full((len(people), place.max() + 1), -1, dtype=np.int64)
            table[person, place] = pairs["item_id"].map(self.item_index).fillna(-1)
            out[:, 0] = self.knn.score_items(people, table)[person, place]
            out[:, 1] = build_ranker_table(pairs, self.likes, self.items, self.as_of,
                                           content=self.vectors,
                                           item_index=self.item_index)["last_item_cos"]
        return pd.DataFrame(out, columns=list(EMBED_COLS))
