# Hybrid Two-Tower with logQ and ID dropout

- **Day:** Day 5
- **Where it runs:** WRITE locally with a tiny run; TRAIN on COLAB/KAGGLE GPU
- **Needs GPU:** YES
- **Claude should read first:** docs/02_architecture.md (Models), src/novarec/models/two_tower.py, plan equation (3)
- **Done when:** two_tower.py with tests; notebook ready.

After it finishes: run `pytest`, review the diff, commit, tick the day in `docs/06_schedule.md`.

---

Context: this is the NovaRec repo (see CLAUDE.md and the docs it points to). Follow CLAUDE.md's hard rules. Explain choices in plain words; I am new to recommender systems.

Implement the hybrid Two-Tower in PyTorch.
- User tower: user ID embedding + mean of history items' content vectors -> 2-layer MLP -> L2-normalise (64-d).
- Item tower: item ID embedding (or shared learned `e_UNK`) + category embedding + content vector -> 2-layer MLP -> L2-normalise (64-d).
- **ID dropout**: during training replace each item's ID embedding with e_UNK with probability p (config id_dropout: 0.3, try 0.5). At inference every cold item (and every item flagged unseen in training) uses e_UNK.
- **Loss**: in-batch softmax with logQ correction exactly as in the plan: `logits = z_u @ z_i.T / tau - log(q[item_ids])`; `cross_entropy(logits, arange(B))`. q = item training frequency / total (smooth + clip to avoid log 0). Flag `logq: false` gives plain in-batch softmax (for the ablation). Also mask duplicate positives of the same item in a batch so they are not treated as negatives.
- Training: AdamW, early stopping on validation Recall@100 (full-catalog, shared evaluate()), checkpoint every epoch, `--resume`.
- `item_embeddings()` computes all item vectors (cold items via e_UNK) and `recommend()` does exact top-k with the dot product (chunked), removing seen items.
- Add switches `use_id`, `use_content` for the ablation.
Tests on toy data: shapes, L2 norm = 1, cold item gets finite vector, ID dropout rate approx p, loss decreases. Run 2 epochs locally on dev_small, then prepare notebooks/05_two_tower.ipynb for the GPU run.
