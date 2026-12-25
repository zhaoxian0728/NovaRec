"""A Two-Tower that also learns from weaker likes, with less weight (version 2, step 4b).

Plain words
-----------
* extra pair = one weaker like (data/weaker_likes.py): a person, a product and a weight.
* Extra pairs are extra training examples. In a batch, each pair's loss counts as much as its weight:
  sum(weight * loss) / sum(weight).
* The "taste" input of a person still comes from likes only. For an extra pair: the likes strictly
  before that review, or zeros if there are none. When recommending, nothing changes.
* The logQ correction is about how often a product appears in the batches, so there every pair counts 1.

The extra pairs are added after the network has its starting weights. So models with the same seed start
from the same weights, with or without extra pairs. Without them, this is exactly TwoTower.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from novarec.data import split

from .two_tower import LOGQ_SMOOTH, TwoTower


def likes_before(like_u: np.ndarray, like_ts: np.ndarray, like_i: np.ndarray, u: np.ndarray,
                 ts: np.ndarray, content: np.ndarray) -> np.ndarray:
    """float32 [len(u), d]: mean content of what person u[j] liked STRICTLY before ts[j], else zeros.

    The likes must be sorted by (person, time)."""
    out = np.zeros((len(u), content.shape[1]), dtype=np.float32)
    first, last = np.searchsorted(like_u, u, "left"), np.searchsorted(like_u, u, "right")
    for j, (a, b) in enumerate(zip(first, last)):
        n = np.searchsorted(like_ts[a:b], ts[j], "left")
        if n:
            out[j] = content[like_i[a:a + n]].mean(axis=0, dtype=np.float64)
    return out


class WeightedTwoTower(TwoTower):
    def fit(self, train, items, *, extra=None, **kw):
        """extra: table with user_id, item_id, ts and weight, or None. Everything else: see TwoTower."""
        self._extra = extra if extra is not None and len(extra) else None
        if self._extra is not None and (kw.get("ckpt_dir") is not None or kw.get("resume")
                                        or kw.get("from_checkpoint")):
            raise ValueError("checkpoints do not know the extra pairs, so they cannot be used together")
        self._likes = split.user_history(train, kw["cutoffs"][kw["window"]])
        self.n_extra, self.pair_weight = 0, None
        super().fit(train, items, **kw)
        del self._extra, self._likes
        return self

    def _train(self, C, eval_fn, ckpt_dir, resume):
        if self._extra is not None:
            self._add_pairs(C)
        super()._train(C, eval_fn, ckpt_dir, resume)

    # ------------------------------------------------------------------ extra pairs
    def _numbers(self, rows):
        """(person, product, time) as arrays; only people and products the model knows."""
        u, i = rows["user_id"].map(self.user_map), rows["item_id"].map(self.item_index)
        ok = (u.notna() & i.notna()).to_numpy()
        return (u[ok].to_numpy(np.int64), i[ok].to_numpy(np.int64), rows["ts"].to_numpy()[ok]), ok

    def _add_pairs(self, C) -> None:
        extra = self._extra
        weight = extra["weight"].to_numpy(np.float32)
        if not (extra["ts"] < C).all():
            raise ValueError("an extra pair is not from before the cutoff")
        if not (np.isfinite(weight) & (weight > 0)).all():
            raise ValueError("every extra pair needs a weight above 0")

        # The likes with their times, in the same order as the training pairs of TwoTower.
        likes = self._likes.sort_values("ts", kind="stable").drop_duplicates(["user_id", "item_id"])
        (lu, li, lts), _ = self._numbers(likes)
        order = np.lexsort((li, lts, lu))
        lu, li, lts = lu[order], li[order], lts[order]
        (u, i, ts), ok = self._numbers(extra)
        weight = weight[ok]
        pairs = np.r_[lu, u] * self.n_items + np.r_[li, i]
        if len(np.unique(pairs)) != len(pairs):
            raise ValueError("an extra pair is repeated, or is also a like")

        content = self.model.content.cpu().numpy()
        n_likes, self.n_extra = len(self.train_u), len(u)
        self.pair_hist = np.vstack([self.pair_hist, likes_before(lu, lts, li, u, ts, content)])
        self.train_u, self.train_i = np.r_[self.train_u, u], np.r_[self.train_i, i]
        self.pair_weight = np.r_[np.ones(n_likes, dtype=np.float32), weight]
        self.trained[i] = True
        self.n_untrained = int((~self.trained[self.catalog_idx]).sum())

        counts = np.bincount(self.train_i, minlength=self.n_items).astype(np.float64)
        q = (counts + LOGQ_SMOOTH) / (counts.sum() + LOGQ_SMOOTH * self.n_items)
        self.log_q = torch.as_tensor(np.log(q), dtype=torch.float32, device=self.device)
        self.say(f"Added {self.n_extra:,} weaker likes, so {len(self.train_u):,} training pairs. "
                 f"{self.n_untrained:,} catalog items are still untrained. {int((~ok).sum()):,} weaker "
                 f"likes were left out (person or product unknown to the model).")

    # ------------------------------------------------------------------ training
    def _batch_loss(self, b: np.ndarray, gen) -> torch.Tensor:
        """The weighted loss of the training pairs b. Except for the weights, the same as in TwoTower."""
        u = torch.as_tensor(self.train_u[b], device=self.device)
        i = torch.as_tensor(self.train_i[b], device=self.device)
        hist = torch.as_tensor(self.pair_hist[b], device=self.device)
        w = torch.as_tensor(self.pair_weight[b], device=self.device)
        drop = self.id_dropout_mask(len(b), gen).to(self.device)
        logits = self.model.user_vec(u, hist) @ self.model.item_vec(i, drop).T / self.params["tau"]
        if self.params["logq"]:
            logits = logits - self.log_q[i][None, :]
        same = (i[:, None] == i[None, :]) | (u[:, None] == u[None, :])
        same.fill_diagonal_(False)                            # the pair itself stays the target
        logits = logits.masked_fill(same, -torch.inf)
        loss = F.cross_entropy(logits, torch.arange(len(b), device=self.device), reduction="none")
        return (w * loss).sum() / w.sum()

    def _epoch(self, epoch: int) -> float:
        if self.pair_weight is None:
            return super()._epoch(epoch)
        order = np.random.default_rng(self.seed + epoch).permutation(len(self.train_u))
        gen = torch.Generator().manual_seed(self.seed + epoch)
        bs, total = self.params["batch_size"], 0.0
        self.model.train()
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            loss = self._batch_loss(b, gen)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item() * float(self.pair_weight[b].sum())
        return total / float(self.pair_weight.sum(dtype=np.float64))
