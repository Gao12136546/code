# Communication-Efficient Heterogeneous Federated Recommendation with LLM-Based Knowledge Enhancement

This repository contains the experimental code for the paper.

## 1. Python Environment

| Task | Local environment | Main dependencies |
|---|---|---|
| Federated training | Python 3.9.21 | torch 2.5.1, numpy, pandas, matplotlib, tqdm |

## 2. Scripts in `llm/`

| Script | Purpose |
|---|---|
| `build_item_description_requests.py` / `build_user_profile_requests.py` | Build batch requests in JSONL format. Generate item descriptions first, then use them to build the user profile requests. |
| `submit_batch_requests.py` / `fetch_batch_results.py` | Submit batch requests, check job status, and export results to CSV. |
| `encode_user_profiles.py` / `encode_item_descriptions.py` | Encode user profiles and item descriptions as 384-dimensional vectors. Save the vectors with their corresponding IDs. |
| `select_pseudo_interactions.py` | Combine collaborative and semantic similarity to select pseudo-interactions for data-sparse clients. |

## 3. Hyperparameters by Dataset

| Dataset | `lr_client` | `num_round` | Best round | `seed` | Client split threshold | Top-k | β (collaborative weight) | Minimum semantic similarity | Pseudo-interaction ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Steam | 0.7 | 48 | 44 | 2026 | 60 | 3 | 0.6 | 0 | 50% |
| Baby | 0.1 | 31 | 1 | 28 | 13 | 3 | 0.6 | 0.3 | 50% |
| CiteULike-a | 0.6 | 101 | 84 | 2026 | 89 | 8 | 0.4 | 0 | 10% |
| Yelp | 0.3 | 48 | 6 | 2026 | 46 | 3 | 0.5 | 0 | 50% |
