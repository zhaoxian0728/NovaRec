"""Baseline B: matrix factorization (MF) trained with the BPR loss (64-d). GPU helpful.

Plain words: every user and every item gets a learned vector of 64 numbers. The score of
(user, item) is the dot product of the two vectors. BPR ("Bayesian Personalized Ranking")
trains them with pairs: for an item the user liked (i+) and a random item (i-), it pushes
s(u, i+) above s(u, i-). Loss = -log sigmoid(s(u,i+) - s(u,i-)), plus weight decay (AdamW).

Cold items (and any item with no positive before C) never appear as i+, so their vectors
are never learned. They all get one fixed, very low score, so they rank below every trained
item. Cold recall near 0 is therefore EXPECTED for this model, not a bug.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from novarec.data import split
from novarec.utils.seed import set_seed

from .torch_base import TorchRetriever

UNTRAINED_SCORE = -1e9    # fixed "neutral" score for items with no learned vector (below all)
NEG_RETRIES = 3           # vectorised resamples when a negative is a known positive


class _MF(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int):
        super().__init__()
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user.weight, std=0.01)
        nn.init.normal_(self.item.weight, std=0.01)

    def forward(self, u, i):
        return (self.user(u) * self.item(i)).sum(-1)


class MFBPR(TorchRetriever):
    ckpt_name = "mf"

    def fit(self, train, items, *, cutoffs: dict, window: str, item_index: dict,
            params: dict | None = None, seed: int = 42, eval_fn=None, ckpt_dir=None,
            resume: bool = False, from_checkpoint: bool = False, device=None,
            verbose: bool = True, **kw):
        """Train on POSITIVES with ts < cutoffs[window]; nothing at or after C is used.

        params: cfg["models"]["mf_bpr"] (dim, lr, weight_decay, epochs, batch_size, patience).
        eval_fn(model) -> float (higher is better), called after each epoch for early stopping;
        None = run all epochs and keep the last. ckpt_dir: writes mf_last.pt every epoch and
        mf.pt for the best epoch. resume: continue from ckpt_dir/mf_last.pt if it exists.
        from_checkpoint: set up the data, then load ckpt_dir/mf.pt (best epoch) without training.
        """
        if params is None:
            from novarec.config import load_config
            params = load_config()["models"]["mf_bpr"]
        self._setup(params, seed, device, verbose, item_index)
        C = cutoffs[window]
        set_seed(seed)

        # Training pairs: one row per (user, liked item) before C.
        h = split.user_history(train, C)[["user_id", "item_id"]].drop_duplicates()
        h = h.assign(i=h["item_id"].map(item_index)).dropna(subset=["i"])
        self.users = sorted(h["user_id"].unique())
        self.user_map = {u: n for n, u in enumerate(self.users)}
        self.train_u = h["user_id"].map(self.user_map).to_numpy(np.int64)
        self.train_i = h["i"].to_numpy(np.int64)
        self.pos_keys = np.unique(self.train_u * self.n_items + self.train_i)
        self.trained = np.zeros(self.n_items, dtype=bool)
        self.trained[self.train_i] = True

        # Negatives come from items known at C (has_meta, global first_ts < C): no future items.
        known = items[items["has_meta"].astype(bool) & (items["first_ts"] < C)]["item_id"]
        self.neg_pool = np.array(sorted(item_index[i] for i in known if i in item_index),
                                 dtype=np.int64)

        self._set_catalog(items, cutoffs, window)
        self.say(f"MF+BPR: {len(self.train_u):,} training positives, {len(self.users):,} users. "
                 f"{self.n_untrained:,} of {self.n_catalog:,} catalog items are untrained "
                 f"(cold, or no positive before C) and get the fixed score {UNTRAINED_SCORE:g}.")

        self.model = _MF(len(self.users), self.n_items, params["dim"]).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=params["lr"],
                                     weight_decay=params["weight_decay"])
        if from_checkpoint:
            self._load_best(C, ckpt_dir)
        else:
            self._train(C, eval_fn, ckpt_dir, resume)
        return self

    # ------------------------------------------------------------------ training
    def _negatives(self, u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One uniform negative per positive; resample (a few times) known positives."""
        neg = self.neg_pool[rng.integers(0, len(self.neg_pool), size=len(u))]
        for _ in range(NEG_RETRIES):
            keys = u * self.n_items + neg
            pos = np.searchsorted(self.pos_keys, keys)
            bad = self.pos_keys[np.clip(pos, 0, len(self.pos_keys) - 1)] == keys
            if not bad.any():
                break
            neg[bad] = self.neg_pool[rng.integers(0, len(self.neg_pool), size=int(bad.sum()))]
        return neg

    def _epoch(self, epoch: int) -> float:
        """One pass over all positives in shuffled mini-batches. Returns the mean loss."""
        rng = np.random.default_rng(self.seed + epoch)       # same epoch -> same batches
        order = rng.permutation(len(self.train_u))
        u, p = self.train_u[order], self.train_i[order]
        n = self._negatives(u, rng)
        bs, total = self.params["batch_size"], 0.0
        self.model.train()
        for s in range(0, len(u), bs):
            ub, pb, nb = (torch.as_tensor(a[s:s + bs], device=self.device) for a in (u, p, n))
            diff = self.model(ub, pb) - self.model(ub, nb)
            loss = -nn.functional.logsigmoid(diff).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item() * len(ub)
        return total / len(u)

    def _extra_state(self):
        return {"users": self.users, "trained": self.trained}

    def _meta(self, C):
        return {"n_users": len(self.users), "n_items": self.n_items, "n_pos": len(self.train_u),
                "cutoff": C, "seed": self.seed, "dim": self.params["dim"]}

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def recommend(self, user_ids, k, seen, chunk_size: int = 512):
        """int array [n_users, k] of item indices, best first, seen removed, -1 padding.

        Scores the catalog for a chunk of users at a time (chunk x catalog, never all users).
        Untrained items (cold, or no positive before C) all get UNTRAINED_SCORE, so they come
        after every trained item. Users with no positive before C have no vector: row of -1.
        """
        self.model.eval()
        user_ids = list(user_ids)
        out = np.full((len(user_ids), k), -1, dtype=np.int64)
        kk = min(k, self.n_catalog)
        if kk == 0:
            return out
        V = self.model.item.weight[torch.as_tensor(self.catalog_idx, device=self.device)]                                   # [catalog, dim]
        untrained = torch.as_tensor(~self.trained[self.catalog_idx], device=self.device)
        for s in range(0, len(user_ids), chunk_size):
            ids = user_ids[s:s + chunk_size]
            uidx = np.array([self.user_map.get(u, -1) for u in ids], dtype=np.int64)
            known = uidx >= 0
            U = self.model.user.weight[torch.as_tensor(np.clip(uidx, 0, None), device=self.device)]
            scores = U @ V.T                                              # [chunk, catalog]
            scores[:, untrained] = UNTRAINED_SCORE
            res = self._topk(scores, ids, seen, kk, known)
            out[s:s + len(ids), :kk] = res
        return out
