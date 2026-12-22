"""Hybrid Two-Tower with ID dropout and in-batch softmax + logQ correction. GPU helpful.

Plain words: one small network (the user tower) turns a user into a 64-number vector, another
(the item tower) turns an item into a 64-number vector; the score is their dot product.
- User tower: user ID embedding + mean content vector of the user's earlier liked items -> MLP.
- Item tower: item ID embedding (or the shared learned "unknown" vector e_UNK) + category
  embedding + content vector -> MLP. Both outputs are scaled to length 1.
- ID dropout: in training, each item's ID embedding is swapped for e_UNK with probability p, so
  the tower also learns to describe items from content alone. At inference every UNTRAINED item
  (no positive before C: cold or no-positive-history) uses e_UNK, so it still gets a real score.
- Loss: in a batch of B (user, liked item) pairs, each user must pick its own item among the B
  items: logits = z_u @ z_i.T / tau - log q[item]; cross_entropy(logits, arange(B)). The -log q
  ("logQ correction") stops popular items from being punished just for appearing often as
  negatives. Same item or same user elsewhere in the batch is masked (not a real negative).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from novarec.data import split
from novarec.utils.seed import set_seed

from .torch_base import TorchRetriever

LOGQ_SMOOTH = 1.0        # add-one smoothing of item frequencies (q never 0)
ITEM_CHUNK = 65536       # items per chunk when computing catalog vectors
HISTORY_BLOCK = 200_000  # rows per block when computing histories (whole users per block)
EMB_STD = 0.1            # initial spread of the learned embeddings


def pair_history(u: np.ndarray, ts: np.ndarray, item: np.ndarray, content: np.ndarray):
    """History vectors without leakage. Rows must be sorted by (u, ts); u = 0..n_users-1.

    Returns (pair_hist [n_rows, d], user_hist [n_users, d]):
    - pair_hist[j]: mean content of user u[j]'s items with ts STRICTLY before ts[j] (never the
      pair's own item, nor items at the same timestamp); zero vector if there are none.
    - user_hist[u]: mean content of all of u's rows (all positives before C, for inference).
    """
    n, d = len(u), content.shape[1]
    starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    ends = np.r_[starts[1:], n]
    pair_hist = np.zeros((n, d), dtype=np.float32)
    user_hist = np.zeros((len(starts), d), dtype=np.float32)
    g = 0
    while g < len(starts):
        g2 = max(int(np.searchsorted(starts, starts[g] + HISTORY_BLOCK)), g + 1)
        a, b = starts[g], ends[g2 - 1]
        x = content[item[a:b]].astype(np.float64)
        cs = np.vstack([np.zeros((1, d)), np.cumsum(x, axis=0)])   # cs[k] = sum of rows < k
        uu, tt, ar = u[a:b], ts[a:b], np.arange(b - a)
        new_user = np.r_[True, uu[1:] != uu[:-1]]
        new_ts = new_user | np.r_[True, tt[1:] != tt[:-1]]
        gstart = np.maximum.accumulate(np.where(new_user, ar, 0))   # first row of the user
        first_same = np.maximum.accumulate(np.where(new_ts, ar, 0))  # first row with this ts
        cnt = first_same - gstart                                    # rows strictly earlier
        s = cs[first_same] - cs[gstart]
        pair_hist[a:b] = np.where(cnt[:, None] > 0, s / np.maximum(cnt, 1)[:, None], 0)
        ls, le = starts[g:g2] - a, ends[g:g2] - a
        user_hist[g:g2] = (cs[le] - cs[ls]) / (le - ls)[:, None]
        g = g2
    return pair_hist, user_hist


def _mlp(d_in: int, hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, d_out))


class _Net(nn.Module):
    def __init__(self, n_users, n_items, n_cats, content, leaf, p):
        super().__init__()
        dim, hidden, d_c = p["dim"], p["hidden"], content.shape[1]
        self.use_id, self.use_content = p["use_id"], p["use_content"]
        # Fixed inputs (not trained, not saved in checkpoints: they come from artifacts/features).
        self.register_buffer("content", torch.as_tensor(content), persistent=False)
        self.register_buffer("leaf", torch.as_tensor(leaf, dtype=torch.long), persistent=False)
        if self.use_id:
            self.user_id = nn.Embedding(n_users, dim)
            self.item_id = nn.Embedding(n_items, dim)
            self.unk = nn.Parameter(torch.randn(dim) * EMB_STD)        # e_UNK
            nn.init.normal_(self.user_id.weight, std=EMB_STD)
            nn.init.normal_(self.item_id.weight, std=EMB_STD)
        if self.use_content:
            self.cat = nn.Embedding(n_cats, dim)
            nn.init.normal_(self.cat.weight, std=EMB_STD)
        self.user_mlp = _mlp(dim * self.use_id + d_c * self.use_content, hidden, dim)
        self.item_mlp = _mlp(dim * self.use_id + (dim + d_c) * self.use_content, hidden, dim)

    def user_vec(self, uidx, hist):
        parts = ([self.user_id(uidx)] if self.use_id else []) + ([hist] if self.use_content else [])
        return F.normalize(self.user_mlp(torch.cat(parts, -1)), dim=-1)

    def item_vec(self, iidx, use_unk):
        parts = []
        if self.use_id:
            e = self.item_id(iidx)
            parts.append(torch.where(use_unk[:, None], self.unk.expand_as(e), e))
        if self.use_content:
            parts += [self.cat(self.leaf[iidx]), self.content[iidx]]
        return F.normalize(self.item_mlp(torch.cat(parts, -1)), dim=-1)


class TwoTower(TorchRetriever):
    def fit(self, train, items, *, cutoffs: dict, window: str, item_index: dict,
            params: dict | None = None, seed: int = 42, eval_fn=None, ckpt_dir=None,
            resume: bool = False, from_checkpoint: bool = False,
            features_dir="artifacts/features", content=None, leaf=None, device=None,
            verbose: bool = True, **kw):
        """Train on POSITIVES with ts < cutoffs[window] (any window: T0, T1 or T2).

        params: cfg["models"]["two_tower"]. content / leaf: default from
        features_dir/window/{content.npy, categories.npz}. Checkpoints in ckpt_dir:
        two_tower_{window}_last.pt every epoch, two_tower_{window}.pt for the best epoch.
        """
        if params is None:
            from novarec.config import load_config
            params = load_config()["models"]["two_tower"]
        params = {"use_id": True, "use_content": True, **params}
        if not (params["use_id"] or params["use_content"]):
            raise ValueError("use_id and use_content cannot both be false")
        self._setup(params, seed, device, verbose, item_index)
        self.ckpt_name, self.window = f"two_tower_{window}", window
        C = cutoffs[window]
        set_seed(seed)

        d = f"{features_dir}/{window}"
        content = np.load(f"{d}/content.npy") if content is None else content
        leaf = np.load(f"{d}/categories.npz")["leaf"] if leaf is None else leaf
        content = np.asarray(content, dtype=np.float32)
        self.n_cats = int(np.max(leaf)) + 1

        # Training pairs: (user, liked item) before C, earliest time per pair, sorted by (user, ts).
        h = split.user_history(train, C)[["user_id", "item_id", "ts"]]
        h = h.assign(i=h["item_id"].map(item_index)).dropna(subset=["i"])
        h = h.sort_values("ts", kind="stable").drop_duplicates(["user_id", "item_id"])
        self.users = sorted(h["user_id"].unique())
        self.user_map = {u: n for n, u in enumerate(self.users)}
        u = h["user_id"].map(self.user_map).to_numpy(np.int64)
        i = h["i"].to_numpy(np.int64)
        ts = h["ts"].to_numpy()
        order = np.lexsort((i, ts, u))
        self.train_u, self.train_i, ts = u[order], i[order], ts[order]
        self.pair_hist, self.user_hist = pair_history(self.train_u, ts, self.train_i, content)
        self.trained = np.zeros(self.n_items, dtype=bool)
        self.trained[self.train_i] = True

        counts = np.bincount(self.train_i, minlength=self.n_items).astype(np.float64)
        q = (counts + LOGQ_SMOOTH) / (counts.sum() + LOGQ_SMOOTH * self.n_items)
        self.log_q = torch.as_tensor(np.log(np.clip(q, 1e-12, None)), dtype=torch.float32,
                                     device=self.device)

        self._set_catalog(items, cutoffs, window)
        self.say(f"Two-Tower ({window}): {len(self.train_u):,} training positives, "
                 f"{len(self.users):,} users. {self.n_untrained:,} of {self.n_catalog:,} catalog "
                 f"items are untrained (cold, or no positive before C) and use e_UNK.")

        self.d_content = content.shape[1]
        self.model = _Net(len(self.users), self.n_items, self.n_cats, content, leaf,
                          params).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=params["lr"],
                                     weight_decay=params["weight_decay"])
        if from_checkpoint:
            self._load_best(C, ckpt_dir)
        else:
            self._train(C, eval_fn, ckpt_dir, resume)
        return self

    # ------------------------------------------------------------------ training
    def id_dropout_mask(self, n: int, generator=None) -> torch.Tensor:
        """True = use e_UNK instead of the item's ID. Probability p in training, never in eval."""
        mask = torch.rand(n, generator=generator) < self.params["id_dropout"]
        return mask if self.model.training else torch.zeros(n, dtype=torch.bool)

    def _epoch(self, epoch: int) -> float:
        rng = np.random.default_rng(self.seed + epoch)       # same epoch -> same batches
        gen = torch.Generator().manual_seed(self.seed + epoch)
        order = rng.permutation(len(self.train_u))
        bs, tau, total = self.params["batch_size"], self.params["tau"], 0.0
        self.model.train()
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            u = torch.as_tensor(self.train_u[b], device=self.device)
            i = torch.as_tensor(self.train_i[b], device=self.device)
            hist = torch.as_tensor(self.pair_hist[b], device=self.device)
            drop = self.id_dropout_mask(len(b), gen).to(self.device)
            logits = self.model.user_vec(u, hist) @ self.model.item_vec(i, drop).T / tau
            if self.params["logq"]:
                logits = logits - self.log_q[i][None, :]
            same = (i[:, None] == i[None, :]) | (u[:, None] == u[None, :])
            same.fill_diagonal_(False)                        # the pair itself stays the target
            logits = logits.masked_fill(same, -torch.inf)
            loss = F.cross_entropy(logits, torch.arange(len(b), device=self.device))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item() * len(b)
        return total / len(order)

    def _extra_state(self):
        return {"users": self.users, "trained": self.trained}

    def _meta(self, C):
        p = {k: v for k, v in self.params.items() if k not in ("epochs", "patience")}
        return {"n_users": len(self.users), "n_items": self.n_items, "n_pos": len(self.train_u),
                "cutoff": C, "window": self.window, "seed": self.seed,
                "d_content": self.d_content, "n_cats": self.n_cats, "params": p}

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def _catalog_vecs(self) -> torch.Tensor:
        self.model.eval()
        out = []
        for s in range(0, self.n_catalog, ITEM_CHUNK):
            idx = self.catalog_idx[s:s + ITEM_CHUNK]
            unk = torch.as_tensor(~self.trained[idx], device=self.device)
            out.append(self.model.item_vec(torch.as_tensor(idx, device=self.device), unk))
        return torch.cat(out) if out else torch.zeros((0, self.params["dim"]), device=self.device)

    def item_embeddings(self) -> np.ndarray:
        """[n_catalog, dim] float32 vectors, rows in self.catalog_idx order (untrained via e_UNK)."""
        return self._catalog_vecs().cpu().numpy()

    @torch.no_grad()
    def _user_vecs(self, uidx: np.ndarray) -> torch.Tensor:
        self.model.eval()
        return self.model.user_vec(torch.as_tensor(uidx, device=self.device),
                                   torch.as_tensor(self.user_hist[uidx], device=self.device))

    def user_embedding(self, user_id):
        """Vector for one user (history = all positives before C), or None if they have none."""
        n = self.user_map.get(user_id)
        return None if n is None else self._user_vecs(np.array([n]))[0].cpu().numpy()

    @torch.no_grad()
    def score_items(self, user_ids, recs, chunk_size: int = 4096) -> np.ndarray:
        """float32 [n_users, k]: Two-Tower score (dot product) of each item in recs for its user.

        recs: item indices as returned by recommend(); NaN for -1 padding or an unknown user.
        """
        recs = np.asarray(recs, dtype=np.int64)
        user_ids = list(user_ids)
        out = np.full(recs.shape, np.nan, dtype=np.float32)
        Z = self._catalog_vecs()
        for s in range(0, len(user_ids), chunk_size):
            uidx = np.array([self.user_map.get(u, -1) for u in user_ids[s:s + chunk_size]])
            r = recs[s:s + chunk_size]
            col = np.where(r >= 0, self.col_of_item[np.clip(r, 0, None)], -1)
            ok = (col >= 0) & (uidx >= 0)[:, None]
            U = self._user_vecs(np.clip(uidx, 0, None))                       # [chunk, dim]
            V = Z[torch.as_tensor(np.clip(col, 0, None), device=self.device)]  # [chunk, k, dim]
            sc = (U[:, None, :] * V).sum(-1).cpu().numpy().astype(np.float32)
            out[s:s + len(r)] = np.where(ok, sc, np.nan)
        return out

    @torch.no_grad()
    def recommend(self, user_ids, k, seen, chunk_size: int = 512):
        """int array [n_users, k]: exact top-k by dot product over the full eligible catalog,
        seen items removed, chunk x catalog at a time, -1 for users without a positive before C."""
        user_ids = list(user_ids)
        out = np.full((len(user_ids), k), -1, dtype=np.int64)
        kk = min(k, self.n_catalog)
        if kk == 0:
            return out
        Z = self._catalog_vecs()
        for s in range(0, len(user_ids), chunk_size):
            ids = user_ids[s:s + chunk_size]
            uidx = np.array([self.user_map.get(u, -1) for u in ids], dtype=np.int64)
            known = uidx >= 0
            scores = self._user_vecs(np.clip(uidx, 0, None)) @ Z.T          # [chunk, catalog]
            out[s:s + len(ids), :kk] = self._topk(scores, ids, seen, kk, known)
        return out
