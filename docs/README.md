# Documentation

Start with the [project README](../README.md): what NovaRec does, the results and how to run it.

| Document | Read it for |
|---|---|
| [Architecture](architecture.md) | The three stages, where the code for each part is, and the design choices |
| [Methods](methods.md) | **The maths.** Each method with its formula, why it is used and what happened |
| [Data and split](data-and-split.md) | Cleaning rules, the time split and what counts as a new item |
| [Evaluation](evaluation.md) | Metrics, success criteria and how the final system was chosen |

## Glossary

| Term | Meaning |
|---|---|
| **Recommender system** | Software that picks which products to show each user. |
| **Interaction** | One user–item event (here: a review). |
| **Positive** | Interaction with rating ≥ 4. We treat it as "user liked it". |
| **Unobserved pair** | User never reviewed item. It is *unknown*, **not** "disliked". |
| **Cold-start** | A new product (or user) with no history. |
| **Cold item** | Item whose GLOBAL first review time (`first_ts`, over all years and users) is at or after the cutoff C: nobody had reviewed it yet when history was frozen. Never inferred from the windowed or subsampled interactions. |
| **Long-tail item** | 1–5 POSITIVE interactions before the cutoff. **Warm**: more than 5. **No-positive-history**: first reviewed before the cutoff (`first_ts` < C) but 0 positives before it; a separate bucket. |
| **Collaborative filtering (CF)** | Recommend using patterns of who liked what, ignoring item content. |
| **Content-based** | Recommend using item descriptions/categories. |
| **Hybrid** | Combines CF-style ID signals and content. |
| **Embedding** | A learned list of numbers (vector) representing a user or item. |
| **Sentence embedding (sentence vector)** | Numbers from a language model that describe the meaning of a text. Version 2 uses MiniLM. |
| **Co-occurrence** | Two products are linked if the same people liked both. |
| **Matrix factorization (MF)** | Learn a vector per user and per item; score = dot product. |
| **BPR** | Training loss: liked item should score higher than a random unseen one. |
| **Two-Tower** | Two neural nets (user tower, item tower) mapping to the same space; score = dot product. |
| **MLP** | Small neural net made of linear layers + ReLU. |
| **ID dropout** | Randomly hide the item-ID embedding in training so the model must use content. |
| **e_UNK** | The shared "unknown ID" embedding used for hidden/cold items. |
| **In-batch softmax** | Treat the other positives in a batch as negatives. Efficient. |
| **logQ correction** | Subtract log(item frequency) from logits to fix popularity bias of in-batch negatives. |
| **τ (temperature)** | Divides the logits; small τ = sharper softmax. |
| **TF–IDF** | Turns text into word-weight vectors (rare words weigh more). |
| **SVD / Truncated SVD** | Compresses big sparse vectors to 128 dense numbers. |
| **L2-normalise** | Scale a vector to length 1 so dot product = cosine. |
| **Cosine similarity** | Similarity of direction of two vectors (−1..1). |
| **FAISS** | Library for fast vector search. `IndexFlatIP` = exact inner-product search. |
| **ANN / HNSW** | Approximate nearest-neighbour search (faster, may miss some). We use exact. |
| **Retrieval / Ranking / Re-ranking** | Stage 1 net / Stage 2 judge / Stage 3 editor. |
| **XGBoost / LambdaMART** | Boosted decision trees trained to order a list so NDCG is high. |
| **Group / qid** | One user's list of candidates; the ranker orders within a group. |
| **MMR** | Maximal Marginal Relevance: pick items that are relevant *and* unlike those already picked. |
| **Recall@K** | Share of the user's held-out positives that appear in our top-K. |
| **NDCG@K** | Like recall but rewards hits near the top (discount 1/log2(rank+1)). |
| **Intra-list diversity** | 1 − mean pairwise cosine in the top-10. |
| **Coverage** | Distinct items shown across all users. |
| **Slice** | Metrics computed only for cold / long-tail / warm (and no-positive-history) target items. |
| **Bootstrap CI** | Resample users 1,000× to get a 95% confidence interval. **Paired** = same users for both models, CI of the difference. |
| **Choose group / check group** | Two halves of the validation users, made for version 2. All choices used the choose group. The check group was scored once, at the end, to confirm them. |
| **Kappa** | How much two raters agree beyond luck: 1 = always, 0 = only luck. **Weighted** = a big disagreement counts more than a small one. |
| **Data leakage** | Using information from the future (or the answers) when training/evaluating. Makes results fake. |
| **As-of time** | Rule: features only use events strictly before this time. |
| **Parquet** | Compact columnar file format; fast to read. |
| **Parent ASIN** | Amazon's product-family id; merges colour/size variants. We use it as item id. |
| **Epoch / batch** | One pass over data / group of examples per step. |
| **Early stopping** | Stop training when validation stops improving. |
| **Latency p50 / p95** | Median / 95th-percentile response time. |
