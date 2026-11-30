# -*- coding: utf-8 -*-
"""Select supplemental items for small clients using collaborative and semantic similarity.

Selection procedure:
1. Hold out each user's most recent interaction for testing.
2. Score each candidate by its mean cosine similarity to the top-k items in the training history.
3. Retrieve the top-M unseen items by collaborative score.
4. Compute semantic cosine similarity between the user profile and each candidate.
5. Apply both thresholds and min-max normalize each score within the user's candidate set.
6. joint_score = beta * collaborative_score + (1-beta) * semantic_score;
7. Select floor(training history length / 2) items per small client when enough candidates qualify.

The CSV contains userId and itemIds, a JSON list of item ID strings.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


SCRIPT_DIR = Path(__file__).resolve().parent
SEMANTIC_DATA = SCRIPT_DIR / "data" / "citeulike-a"


DEFAULT_RATINGS = SEMANTIC_DATA / "ratings.dat"
DEFAULT_COLLABORATIVE_EMBEDDINGS = SEMANTIC_DATA / "citeulike-a_col_emb_item.pt"
DEFAULT_USER_SEMANTIC_EMBEDDINGS = SEMANTIC_DATA / "user_semantic_embeddings.npy"
DEFAULT_USER_IDS = SEMANTIC_DATA / "user_semantic_embeddings_user_ids.npy"
DEFAULT_ITEM_SEMANTIC_EMBEDDINGS = SEMANTIC_DATA / "real_item_semantic_embeddings.npy"
DEFAULT_ITEM_IDS = SEMANTIC_DATA / "real_item_semantic_embeddings_item_ids.npy"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, default=DEFAULT_RATINGS)
    parser.add_argument(
        "--collaborative-embeddings",
        type=Path,
        default=DEFAULT_COLLABORATIVE_EMBEDDINGS,
    )
    parser.add_argument(
        "--user-semantic-embeddings",
        type=Path,
        default=DEFAULT_USER_SEMANTIC_EMBEDDINGS,
    )
    parser.add_argument("--user-ids", type=Path, default=DEFAULT_USER_IDS)
    parser.add_argument(
        "--item-semantic-embeddings",
        type=Path,
        default=DEFAULT_ITEM_SEMANTIC_EMBEDDINGS,
    )
    parser.add_argument("--item-ids", type=Path, default=DEFAULT_ITEM_IDS)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--details-output",
        type=Path,
        default=None,
        help="Optional output for raw, normalized, and joint scores of selected user-item pairs",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.4,
        help="Weight for the collaborative score (semantic weight: 1 - beta)",
    )
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=100,
        help="Number of candidates per user to retrieve by collaborative score",
    )
    parser.add_argument(
        "--top-k-mean",
        type=int,
        default=8,
        help="Number of history items to average for each collaborative score",
    )
    parser.add_argument(
        "--min-collaborative-similarity",
        type=float,
        default=0.0,
        help="Minimum raw collaborative cosine similarity (use -1 to disable)",
    )
    parser.add_argument(
        "--min-semantic-similarity",
        type=float,
        default=0,
        help="Minimum raw semantic cosine similarity (use -1 to disable)",
    )
    parser.add_argument(
        "--split-point",
        type=int,
        default=89,
        help="Users with fewer total interactions than this threshold are small clients",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Users per batch for collaborative similarity computation",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.beta <= 1.0:
        raise ValueError("--beta must be in [0, 1]")
    if args.candidate_pool_size <= 0:
        raise ValueError("--candidate-pool-size must be positive")
    if args.split_point <= 1:
        raise ValueError("--split-point must be greater than 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    for name in ("min_collaborative_similarity", "min_semantic_similarity"):
        value = getattr(args, name)
        if not -1.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in [-1, 1]")


def beta_label(beta: float) -> str:
    return f"{beta:.6f}".rstrip("0").rstrip(".").replace(".", "p")


def read_ratings(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        header=None,
        names=["userId", "itemId", "rating", "timestamp"],
        dtype={"userId": str, "itemId": str},
    )
    frame["userId"] = frame.userId.str.strip()
    frame["itemId"] = frame.itemId.str.strip()
    if frame.userId.eq("").any() or frame.itemId.eq("").any():
        raise ValueError(f"{path} contains empty user or item IDs")
    frame["timestamp"] = pd.to_numeric(frame.timestamp, errors="raise").astype("int64")
    # For tied timestamps, hold out the first interaction in original file order.
    frame["rank_latest"] = frame.groupby("userId").timestamp.rank(
        method="first", ascending=False
    )
    return frame


def load_collaborative_embeddings(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a dictionary")
    required = {"item_embedding_weight", "item_id_map"}
    if not required.issubset(payload):
        raise ValueError(f"Missing fields in {path}: {sorted(required - set(payload))}")

    embeddings = payload["item_embedding_weight"]
    item_id_map = payload["item_id_map"]
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
        raise TypeError("item_embedding_weight must be a two-dimensional tensor")
    if not isinstance(item_id_map, dict):
        raise TypeError("item_id_map must be a dictionary")

    embeddings = embeddings.detach().to(dtype=torch.float32, device="cpu")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Collaborative item vectors contain NaN or infinity")
    expected_indices = set(range(embeddings.shape[0]))
    actual_indices = {int(index) for index in item_id_map}
    if actual_indices != expected_indices:
        raise ValueError("item_id_map keys must match the embedding row indices 0 through N-1")

    item_ids = [str(item_id_map[index]).strip() for index in range(len(embeddings))]
    if any(not item_id for item_id in item_ids) or len(item_ids) != len(set(item_ids)):
        raise ValueError("item_id_map contains empty or duplicate item IDs")
    norms = embeddings.norm(dim=1)
    if (norms <= 0).any() or not torch.isfinite(norms).all():
        raise ValueError("Collaborative item vectors have zero or invalid norms")
    return F.normalize(embeddings, p=2, dim=1), item_ids


def load_numpy_embeddings(embedding_path: Path, ids_path: Path):
    vectors = np.load(embedding_path, allow_pickle=False)
    ids = np.load(ids_path, allow_pickle=False)
    if vectors.ndim != 2 or 0 in vectors.shape:
        raise ValueError(f"Expected a nonempty two-dimensional embedding array: {embedding_path}")
    if vectors.dtype.kind not in "fiu":
        raise ValueError(f"Expected real-valued embeddings: {embedding_path}")
    if ids.ndim != 1 or len(ids) != len(vectors) or ids.dtype.kind not in "US":
        raise ValueError(f"Expected a one-dimensional string ID array matching the embedding rows: {ids_path}")

    ids = np.char.strip(ids.astype(str))
    if np.any(ids == "") or len(set(ids.tolist())) != len(ids):
        raise ValueError(f"Empty or duplicate IDs: {ids_path}")
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError(f"Nonfinite values or zero vectors in {embedding_path}")
    return vectors / norms, ids.tolist()


def minmax_normalize(values: np.ndarray) -> np.ndarray:
    """Normalize scores per user, using 0.5 for constant scores."""
    if len(values) == 0:
        return values.astype(np.float32, copy=True)
    low = float(values.min())
    high = float(values.max())
    if math.isclose(low, high, rel_tol=1e-7, abs_tol=1e-8):
        return np.full(values.shape, 0.5, dtype=np.float32)
    return ((values - low) / (high - low)).astype(np.float32, copy=False)


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.csv")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.output is None:
        args.output = SEMANTIC_DATA / "pseudo_file" / (
            f"min-semantic{args.min_semantic_similarity}_top-k{args.top_k_mean}_beta{beta_label(args.beta)}.csv"
        )

    ratings = read_ratings(args.ratings)
    collaborative, collaborative_item_ids = load_collaborative_embeddings(
        args.collaborative_embeddings
    )
    users_semantic, semantic_user_ids = load_numpy_embeddings(
        args.user_semantic_embeddings, args.user_ids
    )
    items_semantic, semantic_item_ids = load_numpy_embeddings(
        args.item_semantic_embeddings, args.item_ids
    )
    if users_semantic.shape[1] != items_semantic.shape[1]:
        raise ValueError("User and item semantic embedding dimensions differ")

    collaborative_index = {
        item_id: index for index, item_id in enumerate(collaborative_item_ids)
    }
    semantic_item_index = {item_id: index for index, item_id in enumerate(semantic_item_ids)}
    semantic_user_index = {user_id: index for index, user_id in enumerate(semantic_user_ids)}

    rating_items = set(ratings.itemId)
    missing_collaborative = rating_items - set(collaborative_index)
    if missing_collaborative:
        raise ValueError(
            f"Items in ratings missing collaborative vectors (first 10): {sorted(missing_collaborative)[:10]}"
        )

    # Items without semantics may appear in histories, but candidates need both embeddings.
    # Align semantic rows to collaborative rows and mask unavailable candidates.
    missing_candidate_semantic = set(collaborative_item_ids) - set(semantic_item_index)
    candidate_has_semantic = torch.tensor(
        [item_id in semantic_item_index for item_id in collaborative_item_ids],
        dtype=torch.bool,
    )
    aligned_item_semantic = np.zeros(
        (len(collaborative_item_ids), items_semantic.shape[1]), dtype=np.float32
    )
    valid_collaborative_rows = np.flatnonzero(candidate_has_semantic.numpy())
    valid_semantic_rows = [
        semantic_item_index[collaborative_item_ids[index]]
        for index in valid_collaborative_rows
    ]
    aligned_item_semantic[valid_collaborative_rows] = items_semantic[valid_semantic_rows]

    counts = ratings.groupby("userId", sort=False).size()
    user_order = ratings.userId.drop_duplicates().tolist()
    small_users = [user_id for user_id in user_order if counts[user_id] < args.split_point]
    missing_users = [user_id for user_id in small_users if user_id not in semantic_user_index]
    if missing_users:
        raise ValueError(
            f"{len(missing_users)} small clients lack profile embeddings (first 10): {missing_users[:10]}"
        )

    train = ratings[ratings.rank_latest >= 2]
    train_history = {
        user_id: group.itemId.tolist()
        for user_id, group in train.groupby("userId", sort=False)
    }
    all_interacted = {
        user_id: list(dict.fromkeys(group.itemId.tolist()))
        for user_id, group in ratings.groupby("userId", sort=False)
    }

    history_indices = []
    excluded_indices = []
    supplement_counts = []
    for user_id in small_users:
        history = train_history.get(user_id, [])
        unique_history = list(dict.fromkeys(history))
        history_indices.append([collaborative_index[item_id] for item_id in unique_history])
        excluded_indices.append(
            [collaborative_index[item_id] for item_id in all_interacted[user_id]]
        )
        # Compute the supplement count from training interactions, excluding the held-out test record.
        supplement_counts.append(math.floor(len(history) / 2))

    selected_by_user: dict[str, list[str]] = {}
    details_rows: list[dict] = []
    shortage_users = 0
    total_candidates_after_thresholds = 0

    with torch.no_grad():
        for start in range(0, len(small_users), args.batch_size):
            end = min(start + args.batch_size, len(small_users))
            batch_histories = history_indices[start:end]
            max_history = max((len(indices) for indices in batch_histories), default=0)

            if max_history == 0:
                for user_id in small_users[start:end]:
                    selected_by_user[user_id] = []
                continue

            padded_history = torch.zeros((end - start, max_history), dtype=torch.long)
            history_mask = torch.zeros((end - start, max_history), dtype=torch.bool)
            for local_index, indices in enumerate(batch_histories):
                if indices:
                    length = len(indices)
                    padded_history[local_index, :length] = torch.tensor(indices)
                    history_mask[local_index, :length] = True

            history_vectors = collaborative[padded_history]
            pairwise = torch.matmul(history_vectors, collaborative.T)
            pairwise.masked_fill_(~history_mask.unsqueeze(-1), -torch.inf)
            top_count = min(args.top_k_mean, max_history)
            top_history_scores = torch.topk(
                pairwise, k=top_count, dim=1, largest=True, sorted=True
            ).values
            effective_counts = torch.tensor(
                [min(args.top_k_mean, len(indices)) for indices in batch_histories], dtype=torch.long
            )
            rank_mask = (
                torch.arange(top_count).view(1, top_count, 1)
                < effective_counts.view(-1, 1, 1)
            )
            collaborative_scores = (
                top_history_scores.masked_fill(~rank_mask, 0.0).sum(dim=1)
                / effective_counts.clamp_min(1).view(-1, 1)
            )
            collaborative_scores[:, ~candidate_has_semantic] = -torch.inf

            for local_index, excluded in enumerate(excluded_indices[start:end]):
                collaborative_scores[local_index, excluded] = -torch.inf

            available_counts = [
                int(candidate_has_semantic.sum().item())
                - sum(bool(candidate_has_semantic[index]) for index in excluded)
                for excluded in excluded_indices[start:end]
            ]
            max_pool = min(
                max(available_counts, default=0),
                max(
                    args.candidate_pool_size,
                    max(supplement_counts[start:end], default=0),
                ),
            )
            if max_pool == 0:
                candidate_indices = torch.empty((end - start, 0), dtype=torch.long)
                candidate_collaborative_scores = torch.empty(
                    (end - start, 0), dtype=torch.float32
                )
            else:
                candidate_collaborative_scores, candidate_indices = torch.topk(
                    collaborative_scores,
                    k=max_pool,
                    dim=1,
                    largest=True,
                    sorted=True,
                )

            for local_index, user_id in enumerate(small_users[start:end]):
                wanted = supplement_counts[start + local_index]
                pool_size = min(args.candidate_pool_size, available_counts[local_index])
                indices = candidate_indices[local_index, :pool_size].cpu().numpy()
                collaborative_raw = (
                    candidate_collaborative_scores[local_index, :pool_size].cpu().numpy()
                )
                if pool_size == 0 or wanted == 0:
                    selected_by_user[user_id] = []
                    continue

                user_vector = users_semantic[semantic_user_index[user_id]]
                semantic_raw = np.clip(
                    aligned_item_semantic[indices] @ user_vector, -1.0, 1.0
                )
                eligible = (
                    (collaborative_raw >= args.min_collaborative_similarity)
                    & (semantic_raw >= args.min_semantic_similarity)
                )
                indices = indices[eligible]
                collaborative_raw = collaborative_raw[eligible]
                semantic_raw = semantic_raw[eligible]
                total_candidates_after_thresholds += len(indices)

                if len(indices) == 0:
                    selected_by_user[user_id] = []
                    shortage_users += 1
                    continue

                collaborative_normalized = minmax_normalize(collaborative_raw)
                semantic_normalized = minmax_normalize(semantic_raw)
                joint_scores = (
                    args.beta * collaborative_normalized
                    + (1.0 - args.beta) * semantic_normalized
                )
                candidate_ids = np.asarray(
                    [collaborative_item_ids[index] for index in indices]
                )
                # Break joint-score ties by descending collaborative and semantic scores, then ascending item ID.
                order = np.lexsort(
                    (
                        candidate_ids,
                        -semantic_raw,
                        -collaborative_raw,
                        -joint_scores,
                    )
                )
                selected_order = order[:wanted]
                selected_ids = candidate_ids[selected_order].tolist()
                selected_by_user[user_id] = selected_ids
                if len(selected_ids) < wanted:
                    shortage_users += 1

                if args.details_output is not None:
                    for rank, position in enumerate(selected_order, start=1):
                        details_rows.append(
                            {
                                "userId": user_id,
                                "itemId": candidate_ids[position],
                                "rank": rank,
                                "collaborative_similarity": float(
                                    collaborative_raw[position]
                                ),
                                "semantic_similarity": float(semantic_raw[position]),
                                "collaborative_normalized": float(
                                    collaborative_normalized[position]
                                ),
                                "semantic_normalized": float(
                                    semantic_normalized[position]
                                ),
                                "joint_score": float(joint_scores[position]),
                            }
                        )

            print(f"Processed {end}/{len(small_users)} small clients", flush=True)

    result = pd.DataFrame(
        [
            {
                "userId": user_id,
                "itemIds": json.dumps(selected_by_user[user_id], ensure_ascii=False),
            }
            for user_id in small_users
        ],
        columns=["userId", "itemIds"],
    )
    atomic_write_csv(result, args.output)
    if args.details_output is not None:
        details = pd.DataFrame(
            details_rows,
            columns=[
                "userId",
                "itemId",
                "rank",
                "collaborative_similarity",
                "semantic_similarity",
                "collaborative_normalized",
                "semantic_normalized",
                "joint_score",
            ],
        )
        atomic_write_csv(details, args.details_output)

    total_selected = sum(len(items) for items in selected_by_user.values())
    print(f"Small clients: {len(small_users)}")
    print(f"Items in the candidate pool: {len(collaborative_item_ids)}")
    print(f"Candidates excluded for missing semantic embeddings: {len(missing_candidate_semantic)}")
    print(f"Collaborative retrieval top-M: {args.candidate_pool_size}")
    print(
        "Thresholds: "
        f"collaborative >= {args.min_collaborative_similarity}, "
        f"semantic >= {args.min_semantic_similarity}"
    )
    print(
        f"Joint score: {args.beta:.4f} * collaborative + "
        f"{1.0 - args.beta:.4f} * semantic"
    )
    print(f"Candidates remaining after filtering: {total_candidates_after_thresholds}")
    print(f"Supplemental items selected: {total_selected}")
    print(f"Clients with fewer supplemental items than requested: {shortage_users}")
    print(f"Output: {args.output.resolve()}")
    if args.details_output is not None:
        print(f"Detailed output: {args.details_output.resolve()}")


if __name__ == "__main__":
    main()
