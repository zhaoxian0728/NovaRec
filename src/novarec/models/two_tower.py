"""Day 5. Hybrid Two-Tower with ID dropout and in-batch softmax + logQ correction. GPU needed.

User tower: user ID emb + mean of past items' content -> MLP -> L2-norm (64-d)
Item tower: item ID emb (or shared e_UNK with prob p during training; ALWAYS e_UNK for cold items
            at inference) + category emb + content vec -> MLP -> L2-norm (64-d)
Loss: logits = z_u @ z_i.T / tau - log(q[item_ids]); cross_entropy(logits, arange(B)).
"""
from .base import Retriever


class TwoTower(Retriever):
    def fit(self, train, items, **kw):
        raise NotImplementedError("Day 5")

    def item_embeddings(self):
        """All item vectors (cold items use e_UNK). Used to build the FAISS index."""
        raise NotImplementedError("Day 5")

    def user_embedding(self, user_id):
        raise NotImplementedError("Day 5")

    def recommend(self, user_ids, k, seen):
        raise NotImplementedError("Day 5")
