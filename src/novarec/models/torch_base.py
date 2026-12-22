"""Shared plumbing for the PyTorch retrievers (MF+BPR, Two-Tower).

Plain words: both models train epoch by epoch, check a validation score after each epoch, keep
the best weights, write checkpoints so a run can resume, and at the end pick the top-k unseen
catalog items for each user in chunks. That common part lives here; each model only adds its
own data preparation, network, `_epoch` and scoring.

Files (in ckpt_dir): {ckpt_name}_last.pt every epoch, {ckpt_name}.pt for the best epoch.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from novarec.data import split

from .base import Retriever
from .popularity import CATALOG_WINDOW


class TorchRetriever(Retriever):
    ckpt_name = "model"        # subclasses set this (e.g. "mf", "two_tower_T1")

    # ------------------------------------------------------------------ setup
    def _setup(self, params: dict, seed: int, device, verbose: bool, item_index: dict):
        self.params, self.seed = dict(params), seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.say = print if verbose else (lambda *a, **k: None)
        self.item_index = item_index
        self.n_items = len(item_index)

    def _set_catalog(self, items, cutoffs: dict, window: str):
        """Catalog to recommend from (e.g. validation catalog for T1; cold items included)."""
        catalog = split.eligible_catalog(items, cutoffs, CATALOG_WINDOW[window])
        self.catalog_idx = np.array([self.item_index[i] for i in catalog], dtype=np.int64)
        self.n_catalog = len(self.catalog_idx)
        self.col_of_item = np.full(self.n_items, -1, dtype=np.int64)
        self.col_of_item[self.catalog_idx] = np.arange(self.n_catalog)
        self.n_untrained = int((~self.trained[self.catalog_idx]).sum())

    # ------------------------------------------------------------------ hooks
    def _epoch(self, epoch: int) -> float:
        raise NotImplementedError

    def _meta(self, C) -> dict:
        raise NotImplementedError

    def _extra_state(self) -> dict:
        return {}

    def _state(self, epoch, C):
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "epoch": epoch,
                "best_score": self.best_score, "best_epoch": self.best_epoch, "bad": self.bad,
                "best_state": self.best_state, "history": self.history, "done": self.done,
                **self._extra_state(), "meta": self._meta(C)}

    def _read_ckpt(self, path: Path, C, hint: str):
        st = torch.load(path, map_location=self.device, weights_only=False)
        if st["meta"] != self._meta(C):
            raise ValueError(f"{path} was made for different data/settings: "
                             f"{st['meta']} vs {self._meta(C)}. {hint}")
        return st

    # ------------------------------------------------------------------ training loop
    def _load_best(self, C, ckpt_dir):
        """Load the best checkpoint ({ckpt_name}.pt) without training."""
        path = Path(ckpt_dir) / f"{self.ckpt_name}.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: train this model first.")
        st = self._read_ckpt(path, C, "Retrain it with the current data and settings.")
        self.model.load_state_dict(st["model"])
        self.history, self.best_score, self.best_epoch = st["history"], st["best_score"], st["epoch"]
        self.say(f"Loaded {path} (epoch {st['epoch'] + 1}); no training.")

    def _train(self, C, eval_fn, ckpt_dir, resume):
        self.history, self.best_score, self.best_epoch, self.bad = [], -np.inf, -1, 0
        self.best_state, self.done, start = None, False, 0
        ckpt = Path(ckpt_dir) if ckpt_dir is not None else None
        if ckpt is not None:
            ckpt.mkdir(parents=True, exist_ok=True)
        last_name, best_name = f"{self.ckpt_name}_last.pt", f"{self.ckpt_name}.pt"
        if resume:
            if ckpt is None:
                raise ValueError("resume=True needs ckpt_dir")
            last = ckpt / last_name
            if last.exists():
                st = self._read_ckpt(last, C, "Delete it or drop --resume.")
                self.model.load_state_dict(st["model"])
                self.opt.load_state_dict(st["opt"])
                for k in ("history", "best_score", "best_epoch", "bad", "best_state", "done"):
                    setattr(self, k, st[k])
                start = st["epoch"] + 1
                self.say(f"Resumed from {last} after epoch {st['epoch'] + 1}.")
            else:
                self.say(f"No {last} yet; starting from scratch.")

        for epoch in range(start, self.params["epochs"]):
            if self.done:
                break
            loss = self._epoch(epoch)
            score = float(eval_fn(self)) if eval_fn is not None else float(epoch)
            improved = score > self.best_score
            if improved:
                self.best_score, self.best_epoch, self.bad = score, epoch, 0
                self.best_state = copy.deepcopy({k: v.detach().cpu()
                                                 for k, v in self.model.state_dict().items()})
            else:
                self.bad += 1
            self.history.append({"epoch": epoch + 1, "loss": loss,
                                 "val": score if eval_fn is not None else None})
            self.done = self.bad >= self.params["patience"]        # early stop: never resume past it
            val = f", val Recall@100 {score:.4f}" if eval_fn is not None else ""
            self.say(f"epoch {epoch + 1}: loss {loss:.4f}{val}{' (best)' if improved else ''}")
            if ckpt is not None:
                state = self._state(epoch, C)
                torch.save(state, ckpt / last_name)
                if improved:
                    torch.save(state, ckpt / best_name)
            if self.bad >= self.params["patience"]:
                self.say(f"Early stop: no improvement for {self.bad} epochs.")
                break
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
            self.say(f"Using the best epoch: {self.best_epoch + 1}.")

    # ------------------------------------------------------------------ inference helpers
    def _seen_cols(self, ids, seen):
        """(rows, cols) of already-seen catalog items for a chunk of users."""
        rows, cols = [], []
        for j, u in enumerate(ids):
            items_seen = seen.get(u, ()) if hasattr(seen, "get") else ()
            c = [self.col_of_item[self.item_index[i]] for i in items_seen if i in self.item_index]
            c = [x for x in c if x >= 0]
            rows += [j] * len(c)
            cols += c
        return rows, cols

    def _topk(self, scores, ids, seen, kk: int, known: np.ndarray) -> np.ndarray:
        """Remove seen items, take top-kk (best first) and map to item indices; -1 padding."""
        rows, cols = self._seen_cols(ids, seen)
        if rows:
            scores[torch.as_tensor(rows, device=self.device),
                   torch.as_tensor(cols, device=self.device)] = -torch.inf
        cat = torch.as_tensor(self.catalog_idx, device=self.device)
        top_sc, top = torch.topk(scores, kk, dim=1)                       # sorted, best first
        res = torch.where(torch.isfinite(top_sc), cat[top], -1).cpu().numpy()
        res[~known] = -1
        return res
