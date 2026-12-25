# Methods

The formulas follow the code, which sometimes differs from the textbook. Settings come from `configs/default.yaml`, with `configs/final.yaml` on top. Results are test results unless marked "validation". Paths are inside [`src/novarec/`](../src/novarec).

A **like** is a 4 or 5 star review. A **cold** item had no review from anyone before the cutoff date. A **warm** item had more than 5 likes.

## 1. TF-IDF and SVD

**Problem.** A model needs numbers, not text. New items have text but no likes.

**Idea.** TF-IDF gives each word a weight: high if it is common in this item but rare in others. SVD squeezes that long list into 128 numbers, so items with similar text get similar numbers.

**Formula.** `data/features.py`, `build_item_features`

$$
w_{t,d} = n_{t,d}\left(\ln\frac{1+N}{1+N_t} + 1\right), \qquad c_d = \frac{V^\top \hat{w}_d}{\lVert V^\top \hat{w}_d \rVert}
$$

- $n_{t,d}$: times term $t$ (a word or word pair) appears in item $d$. At most 50,000 terms are kept.
- $N$: items used for fitting. $N_t$: how many of them contain $t$.
- $\hat{w}_d$: the item's weights, scaled to length 1. $V$: the 128 directions SVD learned.
- $c_d$: the content vector, length 1, so a dot product of two is their cosine similarity.

The "1+" terms are scikit-learn's default smoothing. The data is not centred first, so this is not PCA.

**Why here.** It gives new items a vector. Only items first seen before the cutoff are used for fitting. **Weakness:** it matches words, not meaning.

**Result.** The 128 numbers keep 15.8% of the variance. ContentKNN, which uses only these vectors, had the best cold Recall@100: 0.0294.

## 2. MF with BPR

**Problem.** We know what people liked, but not what they disliked.

**Idea.** Matrix factorization (MF) gives every user and item 64 learned numbers. BPR trains them in pairs: a liked item should score higher than a random one.

**Formula.** `models/mf_bpr.py`, `_MF.forward`, `_negatives` and `_epoch`

$$
s(u,i) = p_u \cdot q_i, \qquad L = -\frac{1}{B}\sum_{(u,i,j)} \ln \sigma\big(s(u,i) - s(u,j)\big)
$$

- $p_u, q_i$: the user and item vectors. $s$: the score.
- $i$: a liked item. $j$: a random item known before the cutoff, redrawn up to 3 times if the user already liked it.
- $\sigma(x) = 1/(1+e^{-x})$. $B$: pairs in the batch (4,096).

The textbook adds a penalty on large weights to the loss. Here the AdamW optimizer shrinks the weights in a separate step (weight decay 0.000001).

**Why here.** It is the baseline that uses only IDs. **Weakness:** an item with no likes learns nothing, so the code gives it a fixed score of -1,000,000,000.

**Result.** Recall@100 was 0.0163, below Popularity (0.0204), and 0 on cold items. It was never tuned.

## 3. Two-Tower with in-batch softmax and temperature

**Problem.** Pick 100 candidates from 300,656 items, using both IDs and text.

**Idea.** One small network turns a user into 64 numbers; another does the same for an item. In training, each user must pick their own liked item from the batch. The other items act as wrong answers.

**Formula.** `models/two_tower.py`, `_Net` and `TwoTower._epoch` (section 4 adds one term)

$$
\ell_{ab} = \frac{z_a \cdot v_b}{\tau}, \qquad L = -\frac{1}{B}\sum_{a=1}^{B} \ln \frac{e^{\ell_{aa}}}{\sum_{b \in A_a} e^{\ell_{ab}}}
$$

- $z_a$: user vector of pair $a$, from the user ID and the average content of **earlier** liked items.
- $v_b$: item vector of pair $b$, from item ID, category and content. Both have length 1.
- $\tau = 0.05$: the temperature. A smaller value punishes close wrong answers harder.
- $B$: batch size (2,048). $A_a$: pair $a$ plus the pairs with a different user **and** a different item. The rest are not real wrong answers, so they are hidden.

When recommending, the score is just $z \cdot v$.

**Why here.** Text lets it score new items; IDs add accuracy on warm ones. Temperature 0.05 and weight decay 1.0 were picked on validation by a rule fixed in advance. **Weakness:** it overfits quickly, so the final model trains for only 2 epochs.

**Result.** Recall@100 was 0.0546, the best of the four models. On cold items it got 0.0094 and lost to ContentKNN, so success criterion 1 failed. Tuning raised overall Recall@100 from 0.0478 to 0.0495 (validation).

## 4. logQ correction

**Problem.** Popular items are wrong answers too often, because they appear in many batches.

**Idea.** In training only, subtract the log of how common an item is from its score.

**Formula.** `models/two_tower.py`, `TwoTower.fit` and `_epoch`

$$
\ell_{ab} = \frac{z_a \cdot v_b}{\tau} - \ln q_b, \qquad q_b = \frac{m_b + 1}{M + I}
$$

- $m_b$: training likes of item $b$. $M$: all training likes. $I$: number of items.
- $q_b$: the item's share of likes, an estimate of how often it lands in a batch. The $+1$ avoids $\ln 0$.

**Why here.** To correct that popularity bias. **Weakness:** it helps warm items at the cost of cold ones.

**Result** (validation, Recall@100, before tuning):

| | All | Cold | Warm |
|---|---|---|---|
| With logQ | 0.0478 | 0.0073 | 0.0910 |
| Without | 0.0109 | 0.0134 | 0.0106 |

## 5. ID dropout

**Problem.** The model can lean on item IDs and ignore text. New items have no trained ID.

**Idea.** In training, replace 30% of item IDs at random with one shared "unknown" vector. The model must then use the text.

**Formula.** `models/two_tower.py`, `id_dropout_mask` and `_Net.item_vec`

$$
\tilde{e}_i = m_i e_{\text{UNK}} + (1 - m_i) e_i, \qquad P(m_i = 1) = p = 0.3
$$

- $e_i$: the item's own ID vector. $e_{\text{UNK}}$: the shared unknown vector, also learned.
- $m_i$: 1 if the ID is hidden, else 0. $\tilde{e}_i$: what the item network receives.

Normal dropout zeroes single numbers and rescales the rest; this swaps the whole vector. User IDs are never hidden. When recommending, items without likes always use $e_{\text{UNK}}$.

**Why here.** It prepares the model for new items. **Weakness:** it hides useful information about warm items.

**Result.** 30% beat 50%: Recall@100 0.0478 against 0.0459, and 0.0073 against 0.0066 on cold items (validation). I did not try 0% on the hybrid, so the effect of ID dropout itself is unknown.

## 6. XGBoost LambdaMART

**Problem.** The Two-Tower finds candidates, but its order can be improved.

**Idea.** Build small decision trees one after another, each fixing the ordering mistakes of the earlier ones. A pair of items counts more if swapping them would change NDCG more.

**Formula.** `ranking/xgb_ranker.py`, `train_ranker`, using XGBoost's `rank:ndcg`. For a liked item $i$ and another item $j$ of the same user, the push on their scores is:

$$
\lambda_{ij} = \big(1 - \sigma(s_i - s_j)\big) \frac{\lvert \Delta \text{NDCG}_{ij} \rvert}{\lvert s_i - s_j \rvert + 0.01}
$$

- $s_i, s_j$: current ranker scores. $\sigma$: as in section 2.
- $\Delta \text{NDCG}_{ij}$: how much NDCG changes if the two swap places.
- $i$ is pushed up by $\lambda_{ij}$, and $j$ down by the same amount.

The textbook version does not divide by the score gap. That is an XGBoost default. So are two more details: one item of the pair must be in the current top 32, and the pushes are rescaled per user.

**Why here.** It combines 13 clues, such as recent popularity and item age. Only about 2,800 users could teach the validation ranker, so I kept it small: depth 4, learning rate 0.05. **Weakness:** it can only re-order the 100 candidates, never add a missing item.

**Trees really used.** The limit is 500, but training stops after 30 without improvement. The final test ranker uses **17 trees** (47 were built). The validation ranker used 50.

**Result.** NDCG@10 rose from 0.0066 to 0.0082: +0.0016 [+0.0005, +0.0025]. The warm gain alone is not clear, and the cold gain comes from only about 10 users.

## 7. MMR

**Problem.** The best 10 scores can be 10 near-identical products.

**Idea.** Build the list one item at a time. Each step rewards a high ranker score and penalises looking like an item already chosen.

**Formula.** `rerank/mmr.py`, `mmr` and `mmr_batch`

$$
i^{\ast} = \arg\max_{i \notin S}\Big[\lambda \hat{s}_i - (1-\lambda)\max_{j \in S}\cos(c_i, c_j)\Big]
$$

- $S$: items already chosen. For the first pick, the similarity part is 0.
- $\hat{s}_i$: ranker score, rescaled per user so the lowest is 0 and the highest is 1.
- $c_i$: content vector from section 1. $\lambda = 0.85$: weight on relevance; 1.0 would switch MMR off.

**Example (made-up numbers).** Scores: tent A 3.0, tent B 2.8, lamp 2.7, mug 1.0. The tents have identical text; the lamp is unrelated. Tent A goes first. For second place:

- Tent B: 0.85 × 0.90 − 0.15 × 1 = 0.615
- Lamp: 0.85 × 0.85 − 0.15 × 0 = 0.7225

The lamp wins, so the top 3 is tent A, lamp, tent B.

**Why here.** It avoids near-copies. Of the values tried, 0.85 gave the most variety while keeping at least 98% of the ranker's NDCG@10 (validation). **Weakness:** one hand-set number for every user.

**Result.** Diversity rose by 0.0542 [+0.0531, +0.0553], and 99.6% of NDCG@10 was kept.

## 8. Measuring quality

**Problem.** Were the right items found, near the top, in a varied list? Is a difference more than luck?

**Idea.** Recall@K counts the liked items found. NDCG@K also rewards placing them higher. Diversity measures how different the items are. The bootstrap redraws users to see how much a result moves.

**Formulas.** `eval/metrics.py`, `recall_at_k` and `ndcg_at_k`; `eval/diversity.py`, `intra_list_diversity`

$$
\text{Recall@}K = \frac{h}{\lvert G \rvert}, \qquad \text{NDCG@}K = \frac{\sum_{r=1}^{K} \text{rel}_r / \log_2(r+1)}{\sum_{r=1}^{\min(\lvert G \rvert, K)} 1/\log_2(r+1)}
$$

$$
\text{Diversity} = 1 - \frac{2}{k(k-1)}\sum_{i \lt j}\cos(c_i, c_j)
$$

- $G$: items the user liked later. $h$: how many of them are in the top $K$.
- $r$: position in the list. $\text{rel}_r$: 1 if the item there is in $G$, else 0.
- $k$: items in the list (10). $c_i$: content vectors.

Recall divides by all of $G$, even if it is larger than $K$. Users with an empty $G$ are skipped.

**Example (made-up numbers).** Of 5 items shown, the 2 liked ones are at positions 2 and 5. The top of the NDCG fraction is 0.631 + 0.387 = 1.018. The best possible is 1 + 0.631 = 1.631. So NDCG@5 = **0.624**, but Recall@5 = 1.0: all found, not in the best order.

**Paired bootstrap CI.** `eval/bootstrap.py`, `paired_bootstrap_diff`

$$
d_u = a_u - b_u, \qquad \text{CI} = \big[Q_{0.025}(\bar{d}^{\ast}), Q_{0.975}(\bar{d}^{\ast})\big]
$$

- $a_u, b_u$: scores of models A and B for the same user $u$.
- $\bar{d}^{\ast}$: the mean of $d_u$ over users drawn at random with repeats, done 1,000 times.
- $Q$: percentile, so this is the middle 95% of those means. If it excludes 0, luck is an unlikely cause.

**Why here.** Every model gets the same test, on the same users and the full catalog. **Weakness:** an unreviewed item counts as wrong, even if the user would like it. The CI also ignores training luck: I used one random seed.

**Result.** Diversity went from 0.537 (Two-Tower) to 0.572 (ranker) to 0.626 (MMR).

## Choices I did not compare

- A pretrained sentence encoder instead of TF-IDF and SVD.
- LightGBM instead of XGBoost.
- Other vector sizes than 128 (content) and 64 (users and items).
- More values for $\lambda$ (I tried 0.7, 0.85 and 1.0) and for ID dropout (I tried 0.3 and 0.5).
