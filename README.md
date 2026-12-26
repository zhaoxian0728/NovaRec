# NovaRec

An end-to-end recommender system that picks 10 products for each person from about 300,000 sports and outdoor items, and tests whether product text can help brand-new items get recommended.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Two--Tower-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ranker-1F77B4)
![FastAPI](https://img.shields.io/badge/FastAPI-demo-009688?logo=fastapi&logoColor=white)

## 🌟 Highlights

The first five points are about version 1. The last one is about version 2, a later improvement that runs offline only.

- **The Two-Tower model finds about 2.7x more of what people liked than a bestseller list.** Recall@100 (the share of a person's later liked items that appear in 100 suggestions) is 0.0546, against 0.0204.
- **The XGBoost ranker improves the top 10 by about 24%.** NDCG@10 (a score that is higher when correct items are nearer the top) goes from 0.0066 to 0.0082.
- **Fast on a laptop.** 95% of requests finish within 9.5 ms over HTTP (p95 latency), with no GPU.
- **4 of 5 success criteria passed.** They were set before the test.
- **The one that failed:** on new items, the hybrid model did not beat ContentKNN, a simple text-similarity method.
- **Version 2 improves the top 10 by about 31% (validation).** On 21,792 people not used for any version 2 choice, NDCG@10 rises from 0.0074 to 0.0097 (+0.0023, 95% CI [+0.0016, +0.0031]). This cannot be compared with the test numbers above. See [Version 2](#version-2-validation).

## ℹ️ Overview

**The problem.** Shops often recommend products based on past purchases and reviews. A new product has none, so it is hardly ever shown. This is called the cold-start problem.

**What NovaRec does.** It picks 100 candidate products for a person, sorts them, and returns a varied top 10. It uses each product's title, description and category, so a new product can be suggested too.

**The data.** Amazon Reviews 2023, Sports and Outdoors. From 19.6 million raw reviews I kept the last 3 years and people with at least 3 liked items. A like is a 4 or 5 star review from a verified purchase. That leaves 1,211,462 reviews from 235,719 people on 300,656 products.

I built NovaRec to learn how recommendation systems work by building one end to end. I wanted hands-on experience with cleaning messy data, engineering features and finding useful signals, and then comparing different algorithms fairly on the same data.

Author: Tan Zhao Xian ([zhaoxian0728](https://github.com/zhaoxian0728))

## 🧭 How it works

The diagram and the list below show version 1.

```mermaid
flowchart TD
    A["Raw reviews and metadata"] --> B["Cleaning (ETL)"]
    B --> C["Time split"]
    C --> D["Text features"]
    D --> E["Two-Tower: top 100"]
    E --> F["XGBoost ranker"]
    F --> G["MMR: varied top 10"]
    G --> H["FastAPI"]
```

- **Cleaning (ETL):** reads the large files line by line to save memory, then removes duplicates and rows that cannot be used.
- **Time split:** trains on the past and tests on the future, as in real use.
- **Text features:** turns each product's text into 128 numbers (TF-IDF, then SVD), so new products can be compared with old ones.
- **Two-Tower (the hybrid model):** one small neural network for people and one for products. It uses both IDs and text to pick 100 candidates from the whole catalog.
- **XGBoost ranker:** re-sorts the 100 using 13 clues, such as recent popularity and product age, to put better items first.
- **MMR (Maximal Marginal Relevance):** avoids filling the top 10 with near-identical products.
- **API:** FastAPI serves the result, and FAISS does the fast vector search.
- **More detail:** [docs/methods.md](docs/methods.md) explains each method, with its formula and what happened. [docs/architecture.md](docs/architecture.md) shows how the parts fit together.

### What version 2 changes

Version 2 keeps the same steps and the same Two-Tower. These parts are different:

- **Two sources of candidates:** 75 of the 100 candidates come from the Two-Tower. The other 25 come from a text search with sentence vectors from a small language model, MiniLM ([`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)). These vectors compare meaning instead of words.
- **18 clues instead of 13:** three new ones are about products liked by the same people, and two come from the new text vectors.
- **The average of 10 rankers:** they differ only in their seed, the number that starts the random choices in training. One seed alone moved the result about as much as the gains I looked for.
- **MMR stays at 0.85.** I tried six values, and the same one won again.

## 📊 Results

All results in this section are on the test set, which was scored once, unless marked "validation". Validation is the earlier period I used to make choices. Tables 1 and 2 show version 1.

**Table 1. Finding candidates (Recall@100).** "New items" had no review by anyone before the test period.

| Model | All items | New (cold) items |
|---|---|---|
| Popularity (bestsellers) | 0.0204 | 0.0000 |
| MF+BPR (learns from IDs only, untuned) | 0.0163 | 0.0000 |
| ContentKNN (text similarity only) | 0.0185 | **0.0294** |
| Two-Tower (hybrid: IDs and text) | **0.0546** | 0.0094 |

![Recall@100 on the test set for each model and item group](reports/figures/test_retrieval.png)

**Table 2. Ordering the top 10.** Diversity is higher when the 10 products are less alike. **Stage C is the final system.** Extra hand-set rules were tried and are switched off.

| Stage | NDCG@10 | Diversity |
|---|---|---|
| A: Two-Tower order | 0.0066 | 0.537 |
| B: A + XGBoost ranker | 0.0082 | 0.572 |
| **C: B + MMR (final)** | **0.0082** | **0.626** |

![NDCG@10 on the test set for each stage and item group](reports/figures/test_stages.png)

**What this means**

- **Against bestsellers:** the Two-Tower finds about 2.7x more liked items, but most of that gain is on products with more than 5 earlier likes.
- **Criterion 1 FAILED:** on new items, ContentKNN scored 0.0294 and the hybrid 0.0094. The likely reason is that the hybrid learns only from products that already have likes, so it leans towards them. ContentKNN looks only at text and treats old and new products the same.
- **Ranker and MMR:** the ranker put correct items higher. MMR made the list more varied, with no clear change in NDCG@10.
- **Why the scores look low:** each model must find a few items among 300,656 products, with no shortcut list. Histories are also short: about 4.4 liked items per person on average (1,048,835 / 235,719). That average covers the whole 3-year dataset. Models see only the likes before their cutoff date, so the average at training time was slightly lower.

<details>
<summary>Full retrieval results with 95% confidence intervals</summary>

A 95% confidence interval (CI) is the range that holds 95% of the scores when the users are resampled 1,000 times. Item groups: cold = no review before the test period, long-tail = 1 to 5 likes before it, warm = more than 5.

| Model | Recall@100 all | Recall@100 cold | Recall@100 long-tail | Recall@100 warm | NDCG@10 all | NDCG@10 warm |
|---|---|---|---|---|---|---|
| Popularity | 0.0204 [0.0180, 0.0227] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0379 [0.0338, 0.0427] | 0.0013 [0.0009, 0.0019] | 0.0024 [0.0016, 0.0034] |
| MF+BPR (untuned) | 0.0163 [0.0142, 0.0184] | 0.0000 [0.0000, 0.0000] | 0.0016 [0.0005, 0.0030] | 0.0302 [0.0261, 0.0344] | 0.0023 [0.0017, 0.0031] | 0.0043 [0.0030, 0.0057] |
| ContentKNN | 0.0185 [0.0162, 0.0208] | 0.0294 [0.0215, 0.0371] | 0.0225 [0.0181, 0.0274] | 0.0136 [0.0109, 0.0166] | 0.0027 [0.0021, 0.0034] | 0.0015 [0.0010, 0.0022] |
| Two-Tower | 0.0546 [0.0509, 0.0586] | 0.0094 [0.0053, 0.0141] | 0.0036 [0.0021, 0.0056] | 0.1021 [0.0951, 0.1091] | 0.0066 [0.0055, 0.0076] | 0.0125 [0.0106, 0.0149] |

Users scored: 10,174 in total; 1,625 with a cold target, 3,719 with a long-tail target and 6,186 with a warm target. A fifth group, items reviewed before but never liked, is in [test_retrieval.csv](reports/test_retrieval.csv).

ContentKNN also beats the hybrid on long-tail items.

</details>

<details>
<summary>Full stage results, A to D</summary>

Every stage re-orders the same 100 candidates, so Recall@100 does not change. "Paired" means both stages are compared on the same users.

| Stage | NDCG@10 all | NDCG@10 cold | Diversity | Cold share of top 10 | NDCG@10 change from the stage before (paired 95% CI) |
|---|---|---|---|---|---|
| A: Two-Tower | 0.0066 [0.0055, 0.0076] | 0.0000 [0.0000, 0.0000] | 0.537 | 0.0001 | - |
| B: + XGBoost ranker | 0.0082 [0.0069, 0.0094] | 0.0052 [0.0024, 0.0085] | 0.572 | 0.0058 | +0.0016 [+0.0005, +0.0025] |
| C: + MMR (final) | 0.0082 [0.0069, 0.0095] | 0.0052 [0.0024, 0.0085] | 0.626 | 0.0057 | -0.0000 [-0.0003, +0.0003] |
| D: + hand-set rules | 0.0080 [0.0068, 0.0093] | 0.0053 [0.0025, 0.0086] | 0.638 | 0.0111 | -0.0002 [-0.0004, +0.0000] |

- The ranker's gain on warm items alone is not clear: +0.0012 [-0.0004, +0.0028].
- **The hand-set rules (D) are off in the final system.** This was decided on validation: D allows at most 3 products per category and adds a new item if the top 10 has none. On validation it kept only 95.4% of the ranker's NDCG@10, below the 98% limit I had set. It showed more new items, but NDCG@10 on new items fell from 0.0025 to 0.0014 (validation).

</details>

<details>
<summary>The five success criteria</summary>

| # | Criterion, set before the test | Result | Numbers |
|---|---|---|---|
| 1 | Hybrid beats ContentKNN on cold Recall@100 | **FAIL** | difference -0.0200 [-0.0276, -0.0129] |
| 2 | Hybrid warm NDCG@10 is within about 5% of MF+BPR, or the CIs overlap | PASS | 0.0125 vs 0.0043 (MF+BPR was not tuned) |
| 3 | API p95 latency is under 50 ms on CPU | PASS | 9.5 ms (measured later, from [latency.csv](reports/latency.csv)) |
| 4 | Ranker raises NDCG@10 and does not lower it on cold items | PASS | all +0.0016 [+0.0005, +0.0025]; cold +0.0052 [+0.0024, +0.0085] |
| 5 | MMR raises diversity and loses at most about 2% of NDCG@10 | PASS | diversity +0.0542 [+0.0531, +0.0553]; keeps 99.6% of NDCG@10 |

Criteria 1, 2, 4 and 5 come from [test_criteria.csv](reports/test_criteria.csv). Speed (criterion 3) was measured separately, after the test.

</details>

<details>
<summary>Latency</summary>

These times are for version 1. The speed of version 2 was not measured.

p50 is the middle request time. p95 is the time that 95% of requests stay under.

| Part | p50 (ms) | p95 (ms) |
|---|---|---|
| Retrieval (FAISS) | 2.5 | 3.1 |
| Ranking (features and XGBoost) | 1.1 | 1.4 |
| Re-ranking (MMR) | 0.5 | 0.6 |
| Pipeline total | 4.1 | 5.5 |
| **Full request over HTTP** | **7.5** | **9.5** |

Machine: Intel Core i5-1135G7 laptop, 11.7 GB RAM, Windows 11, CPU only. I sent 1,000 requests one at a time, after 50 warm-up requests. This is one user on one machine. It is not a load test and has no network delay.

![Latency per stage and over HTTP](reports/figures/latency.png)

</details>

<details>
<summary>Ablation: which parts of the Two-Tower matter (validation)</summary>

An ablation changes one part of a model to see what that part does. These are **validation** numbers (Recall@100), from before the final tuning.

| Version | All | Cold | Warm |
|---|---|---|---|
| IDs only | 0.0269 | 0.0000 | 0.0512 |
| Text and category only | 0.0435 | 0.0096 | 0.0785 |
| Hybrid, 30% of IDs hidden in training (chosen) | 0.0478 | 0.0073 | 0.0910 |
| Hybrid, 50% of IDs hidden | 0.0459 | 0.0066 | 0.0872 |
| Hybrid, no popularity correction (logQ) | 0.0109 | 0.0134 | 0.0106 |

- Text is what lets the model find new items, and it helps on warm items too.
- Removing the popularity correction helps new items but badly hurts warm ones.
- Even the text-only version stayed below ContentKNN on cold items (0.0096 vs 0.0227, validation). So the IDs alone do not explain why criterion 1 failed.

![Ablation on the validation set](reports/figures/val_ablation.png)

</details>

### Version 2 (validation)

**These are validation results. They cannot be compared with the test results above.** Version 2 was never scored on the test set. For a fair comparison, version 1 is scored here on the same people.

I split the validation users into two halves. All choices for version 2 used one half. The other half, the check group (21,792 people), was scored once, with a rule fixed before: NDCG@10 had to be clearly higher overall, and not clearly lower on new items. Version 2 passed.

**Table 3. Version 1 against version 2 on the check group (validation).** Both are the complete systems, with MMR. The differences are paired: both versions are compared on the same people.

| Measure | Version 1 | Version 2 | Difference [95% CI] |
|---|---|---|---|
| NDCG@10, all items | 0.0074 | **0.0097** | +0.0023 [+0.0016, +0.0031] |
| Recall@10, all items | 0.0125 | **0.0160** | +0.0034 [+0.0023, +0.0046] |
| NDCG@10, new (cold) items | 0.0026 | **0.0122** | +0.0096 [+0.0066, +0.0128] |
| NDCG@10, warm items | 0.0131 | **0.0147** | +0.0016 [+0.0004, +0.0027] |
| Correct products in the top 10 | 481 | **590** | +109 (no CI) |

New items gained the most, but this rests on few cases: 68 correct new products in the top 10, against 21 for version 1.

**What did not get better**

- Overall Recall@100 did not clearly change: +0.0000 [-0.0015, +0.0014].
- Warm Recall@100 fell by 0.0097: -0.0097 [-0.0116, -0.0076]. The likely reason is that the text search took 25 places from the Two-Tower.
- Diversity fell a little, from 0.627 to 0.621.

All numbers: [confirmation.csv](reports/v2/confirmation.csv). All steps: [docs/evaluation.md](docs/evaluation.md#version-2-how-it-was-chosen-and-confirmed).

<details>
<summary>What I tried and dropped (validation)</summary>

These numbers come from the half of the validation users that I used for choices.

- **Longer lists for the ranker:** NDCG@10 fell by 0.0008 with 200 candidates (-0.0008 [-0.0013, -0.0002]) and by 0.0032 with 500 (-0.0032 [-0.0040, -0.0025]), compared with version 1.
- **25 candidates from the TF-IDF text search:** this kept only 91.7% of the overall Recall@100. The limit, fixed before, was 95%. With MiniLM it was 99.0%.
- **Another way to pair products in the ranker's training:** with 500 candidates it raised NDCG@10 from 0.0039 to 0.0066, but no version of it beat version 1 (0.0071). The best one, with 100 candidates, was not clearly different: -0.0000 [-0.0004, +0.0003]. These numbers come from the printed output, because the result table is not in the repo.
- **Learning from weaker likes** (unverified 4 and 5 star reviews, and 3 star reviews): no clear change in Recall@100, -0.0001 [-0.0010, +0.0009].

</details>

<details>
<summary>Do the lists make sense to a reader? (validation, no clear difference between the versions)</summary>

**Why I checked this.** The data knows only reviews. A sensible product that nobody reviewed counts as wrong.

**How.** I took 200 people of the check group. For each one, the top 10 of version 1, version 2 and popularity were mixed without names. Claude, an AI, rated every product in these lists as relevant (1 point), partly relevant (0.5) or not relevant (0), from shortened titles and categories, without keyword rules.

**Check by a person.** I rated 95 of the products myself, from 19 people. The plan was 150 products from 30 people, but I stopped early, before any result was seen. Claude and I gave the same rating in 73.7% of cases. Weighted kappa, which measures agreement beyond luck (1 = always, 0 = only luck), is 0.698. The limit, fixed before, was 0.4.

| System | Average points [95% CI] (validation, 200 people) |
|---|---|
| Version 1 | 0.738 [0.709, 0.767] |
| Version 2 | 0.745 [0.718, 0.772] |
| Popularity | 0.219 [0.192, 0.247] |

**The difference between version 2 and version 1 is not clear: +0.007 [-0.003, +0.017].** Both versions are clearly above popularity.

**What it means.** This check does not show that version 2 looks more relevant to a reader. The confirmed gain of version 2 is in finding products that people later liked.

**Limits**

- 200 people is below this project's limit of 1,000, so this result is marked unstable.
- I am not an expert and not sure of every rating. With only 95 products, kappa itself is uncertain.
- Claude also helped to plan version 2, so it is not an independent judge.
- Ten very common products first got a default rating with exceptions. Before any scoring, Claude judged them again for each person. It could recognise them as popular products, so the comparison with popularity is not fully blind.
- A reader of titles may favour version 2, because it picks by similar text.
- Borderline ratings could come out differently a second time.
- "Relevant" means that it makes sense to a reader, not that the person would buy it.

All numbers: [relevance.csv](reports/v2/relevance.csv).

</details>

## 🚀 Demo

The demo and the API show version 1. Version 2 runs offline only.

The demo needs the exported model files, which are not in this repo (see [Run it yourself](#%EF%B8%8F-run-it-yourself)).

1. Unzip `serving_bundle.zip` (made by `scripts/serving/export_serving.py`) into `artifacts/`, so that `artifacts/serving/settings.json` exists.
2. Start the server from the repo root, with the virtual environment active:
   ```
   python -m uvicorn novarec.serve.api:app
   ```
3. Open http://127.0.0.1:8000/docs and try `/demo_users`, then `/history` and `/recommend`.
4. Or run `python scripts/serving/demo_requests.py` in a second terminal to print a full example.

**A real example** (user `AFIH...`, the first demo user, not picked for good results):

| | Products |
|---|---|
| **Liked before** | Tree-stand climbing sticks; a rope ascender (climbing tool) |
| **Suggested, in order** | 1. trekking poles, 2. camp fry pan, 3. wool blanket, 4. backpack rain cover, 5. light daypack, 6. trekking poles, 7. camping hammock, 8. bike chain cleaner, 9. pickleballs, 10. camping towel |

The camping and hiking items are a loose match for someone who likes the outdoors. The bike chain cleaner and pickleballs are weak suggestions. The list has no climbing or tree-stand gear, and none of the ten is a new item.

## 🔬 Fair testing

- **Split by time.** Three dates, T0 < T1 < T2, cut the data. Validation is T1 to T2. The test is everything after T2, the last 15% of the period.
- **Only the past is used.** Every feature is built from events before the relevant date. Average star ratings and review text are never used, because they can contain information from the future. One exception: people were included if they had at least 3 liked items over the whole 3 years, which includes the test period.
- **Tamper tests.** Unit tests change events after a cutoff date and check that features, models and recommendation lists stay the same.
- **Same rules for every model.** Each one ranks the full catalog and is scored by the same function.
- **Rehearsal first.** The full test script had to reproduce the known validation numbers before it could run on the test set.
- **Frozen lists, one score.** The test recommendations were saved and locked first, then scored once. Nothing was tuned afterwards.

## ⬇️ Run it yourself

**You need** Python 3.10 or newer (I used 3.11). The full pipeline also needs about 13.4 GB of disk space for the raw files, plenty of RAM, and an **NVIDIA GPU for training**. The code uses the GPU if PyTorch finds one, and the CPU otherwise, which is much slower.

**Set up on Windows (PowerShell):**

```powershell
git clone https://github.com/zhaoxian0728/NovaRec.git
cd NovaRec
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

**Set up on Mac or Linux:**

```bash
git clone https://github.com/zhaoxian0728/NovaRec.git
cd NovaRec
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

**Without the data or models** you can run all the tests. They use small made-up data:

```
pytest
```

**The full pipeline, in order.** The data and trained models are not in the repo, because they are too large. These steps create them.

| Step | Command | GPU |
|---|---|---|
| 1. Download the data | `python -m novarec.data.download` | No |
| 2. Clean it | `python -m novarec.data.etl` | No |
| 3. Split by time | `python scripts/data/run_split.py` | No |
| 4. Build text features | `python scripts/data/run_features.py` | No |
| 5. Simple baselines | `python scripts/retrieval/run_popularity.py`<br>`python scripts/retrieval/run_baselines.py` | No |
| 6. MF+BPR | `python scripts/retrieval/run_mf_bpr.py` | **Yes** |
| 7. Two-Tower and ablation | `python scripts/retrieval/run_two_tower.py`<br>`python scripts/retrieval/run_ablation.py` | **Yes** |
| 8. Tuning and final copies | `python scripts/retrieval/tune_two_tower.py`<br>`python scripts/retrieval/train_windows.py` | **Yes** |
| 9. Ranker | `python scripts/ranking/run_ranker.py` | No |
| 10. MMR and rules | `python scripts/ranking/run_rerank.py` | No |
| 11. Final test | `python scripts/evaluation/final_test.py` with `--rehearse`, then `--prepare`, then `--score` | **Yes** |
| 12. Export for the demo | `python scripts/serving/export_serving.py`<br>`python scripts/serving/check_serving.py` | **Yes** |
| 13. Measure latency | `python scripts/evaluation/benchmark_latency.py` | No |

Some steps compare their numbers with mine and stop if they differ. See [Reproducing the results](docs/evaluation.md#reproducing-the-results).

**No GPU?** [notebooks/train_on_cloud_gpu.ipynb](notebooks/train_on_cloud_gpu.ipynb) runs the same steps on a free cloud GPU, such as Google Colab.

**Version 2:** [notebooks/v2_on_cloud_gpu.ipynb](notebooks/v2_on_cloud_gpu.ipynb) runs the version 2 steps in order. It needs the finished version 1 files, and some steps need a GPU. Its settings are in [configs/v2.yaml](configs/v2.yaml).

**Want to look at the data first?** Open [notebooks/explore_data.ipynb](notebooks/explore_data.ipynb) after step 2.

## ⚠️ Limitations and next steps

**Limitations**

- Reviews are not purchases. The ranker learns what people later reviewed, not what they clicked or bought.
- Everything is measured on past data. There was no live test with real users, and the results are not corrected for what Amazon chose to show people.
- A new item is in the catalog only if it got a review in the scoring period. Results on new items, and the ranker's gain on them, may therefore be better than in a real shop. This also applies to version 2's gain on new items.
- The ranker's gain on new items in the test comes from only about 10 users.
- MF+BPR was not tuned, so the comparison with it is not fully fair.
- Version 1 was trained with one random seed. Version 2 averages 10 rankers, but its Two-Tower still has one seed. So I do not know how much the results vary between full training runs.
- The hybrid was tuned with only a small search on validation.
- The balance between relevance and variety is one hand-set number, chosen on validation.
- Product details come from a single snapshot, so I assume they were already known when the product was listed.
- People were included only if they had at least 3 liked items over the whole 3 years, which includes the test period. Results may differ for less active people.
- It covers one product category and one time period. People with no history are not covered.
- Version 2 was not scored on the test set. Its results are validation results.
- Validation also helped to tune version 1, so the check group is not perfectly fresh.
- The speed of version 2 was not measured.

**Next steps**

1. Put version 2 into the API and measure its speed.
2. Test version 2 on a later period or another product category.
3. Tune MF+BPR, and train the Two-Tower with several random seeds.

## 📁 Project structure and credits

```
src/novarec/      the recommender package
  data/           download, cleaning, time split, text features
  models/         Popularity, ContentKNN, MF+BPR, Two-Tower
  ranking/        ranker features and XGBoost
  rerank/         MMR
  eval/           metrics, confidence intervals, diversity
  serve/          FAISS index, live pipeline, API
scripts/          one script per pipeline step
  data/           split, text features
  retrieval/      train, compare and tune the models that find candidates
  ranking/        ranker and re-ranking
  evaluation/     final test, latency
  serving/        export, check and demo requests
notebooks/        explore the data; train on a cloud GPU (optional)
  v2_on_cloud_gpu.ipynb   the version 2 steps
configs/          settings; the final choices are in final.yaml
  v2.yaml         version 2 settings
tests/            tests on small made-up data, grouped like scripts/
reports/          result tables and figures
  v2/             version 2 tables (validation only)
docs/             architecture, methods, data rules, evaluation, glossary
data/, artifacts/ empty here; the steps above fill them
```

More detail, and a glossary, in [docs/](docs/README.md).

**Data:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) by McAuley Lab.

```bibtex
@article{hou2024bridging,
  title={Bridging Language and Items for Retrieval and Recommendation},
  author={Hou, Yupeng and Li, Jiacheng and He, Zhankui and Yan, An and Chen, Xiusi and McAuley, Julian},
  journal={arXiv preprint arXiv:2403.03952},
  year={2024}
}
```

**Tools:** Python, pandas, PyArrow, scikit-learn, PyTorch, XGBoost, FAISS, FastAPI, Matplotlib, pytest and Ruff. Trained on a Google Colab GPU, and built with the help of Claude Code.

**License:** [MIT](LICENSE). The dataset has its own terms.
