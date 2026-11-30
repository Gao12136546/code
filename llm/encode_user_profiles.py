import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# =========================================================
# 1. Configure local paths.
# =========================================================
# Original profiles for all users.
DATASETS = "Yelp"
ORIGINAL_PROFILE_CSV = f"./data/{DATASETS}/user_profiles.csv"

# Regenerated profiles for users who exceeded 256 tokens.
REGENERATED_PROFILE_CSV = (
    f"./data/{DATASETS}/"
    "user_profiles_regenerated_under_190_words.csv"
)

# Local all-MiniLM-L6-v2 model directory.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parents[1] / "checkpoint"

# User embedding and ID output files.
EMBEDDING_OUTPUT = f"./data/{DATASETS}/user_semantic_embeddings.npy"
USER_ID_OUTPUT = f"./data/{DATASETS}/user_semantic_embeddings_user_ids.npy"

# L2-normalize the final vectors when enabled.
NORMALIZE_EMBEDDINGS = True

# Reject profiles that would otherwise be truncated.
REJECT_OVERLONG_PROFILES = False

# Use None for all users or an integer for a trial run.
TEST_USER_NUM = None

USER_ID_COLUMN = "userId"
PROFILE_COLUMN = "user profiles"


# =========================================================
# 2. Save NPY files atomically.
# =========================================================
def atomic_save_npy(array: np.ndarray, output_path: Path) -> None:
    """Write a temporary file before replacing the destination."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_name(
        f"{output_path.stem}.tmp{output_path.suffix}"
    )

    with temp_path.open("wb") as file:
        np.save(file, array, allow_pickle=False)

    os.replace(temp_path, output_path)


# =========================================================
# 3. Read and clean user profiles.
# =========================================================
def read_profile_csv(csv_path: Path, file_description: str) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cannot find {file_description}: {csv_path.resolve()}"
        )

    df = pd.read_csv(
        csv_path,
        usecols=[USER_ID_COLUMN, PROFILE_COLUMN],
        dtype={
            USER_ID_COLUMN: str,
            PROFILE_COLUMN: str,
        },
    )

    df = df.dropna(
        subset=[USER_ID_COLUMN, PROFILE_COLUMN]
    ).copy()

    df[USER_ID_COLUMN] = (
        df[USER_ID_COLUMN].astype(str).str.strip()
    )
    df[PROFILE_COLUMN] = (
        df[PROFILE_COLUMN].astype(str).str.strip()
    )

    df = df[
        (df[USER_ID_COLUMN] != "")
        & (df[PROFILE_COLUMN] != "")
    ].copy()

    duplicated_mask = df[USER_ID_COLUMN].duplicated(keep=False)
    if duplicated_mask.any():
        duplicated_ids = (
            df.loc[duplicated_mask, USER_ID_COLUMN]
            .drop_duplicates()
            .tolist()
        )
        raise ValueError(
            f"Duplicate user IDs in {file_description}: {duplicated_ids[:10]}"
        )

    return df.reset_index(drop=True)



def extract_profile_summaries(profile_df: pd.DataFrame) -> pd.DataFrame:
    """Validate all profiles before model loading; encode only summarization."""
    summaries = []
    errors = []
    for user_id, user_profile in profile_df.itertuples(index=False, name=None):
        try:
            profile = json.loads(user_profile)
            if not isinstance(profile, dict):
                raise ValueError("profile must be a JSON object")
            summary = profile.get("summarization")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("summarization must be a non-empty string")
            summaries.append(summary.strip())
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(
                f"userId={user_id}: {exc}; raw={user_profile[:120]!r}"
            )

    if errors:
        raise ValueError(
            f"Found {len(errors)} invalid user profiles. "
            "Regenerate or correct these records in the source CSV before encoding. "
            "No embedding files have been written.\n"
            + "\n".join(errors[:10])
        )

    result = profile_df.copy()
    result[PROFILE_COLUMN] = summaries
    return result


def load_profiles():
    original_df = read_profile_csv(
        Path(ORIGINAL_PROFILE_CSV),
        "original user profile file",
    )

    return original_df


# =========================================================
# 4. Replace original profiles by user ID.
# =========================================================
def load_merged_profiles() -> pd.DataFrame:
    original_df = read_profile_csv(
        Path(ORIGINAL_PROFILE_CSV),
        "original user profile file",
    )
    regenerated_df = read_profile_csv(
        Path(REGENERATED_PROFILE_CSV),
        "regenerated user profile file",
    )

    original_user_ids = set(original_df[USER_ID_COLUMN])
    regenerated_user_ids = set(regenerated_df[USER_ID_COLUMN])

    missing_user_ids = sorted(
        regenerated_user_ids - original_user_ids
    )
    if missing_user_ids:
        raise ValueError(
            "Regenerated user IDs missing from the original profile file: "
            f"{missing_user_ids[:10]}"
        )

    regenerated_profile_map = dict(
        zip(
            regenerated_df[USER_ID_COLUMN],
            regenerated_df[PROFILE_COLUMN],
        )
    )

    # Update matching profiles while preserving the original row order.
    override_mask = original_df[USER_ID_COLUMN].isin(
        regenerated_profile_map
    )
    original_df.loc[override_mask, PROFILE_COLUMN] = (
        original_df.loc[override_mask, USER_ID_COLUMN]
        .map(regenerated_profile_map)
    )

    print(f"Original users: {len(original_df)}")
    print(f"Regenerated users: {len(regenerated_df)}")
    print(f"Profiles replaced: {int(override_mask.sum())}")

    return original_df


# =========================================================
# 5. Check whether updated profiles exceed the token limit.
# =========================================================
def find_overlong_profiles(
    profile_df: pd.DataFrame,
    model: SentenceTransformer,
) -> list[dict]:
    tokenizer = model.tokenizer
    max_seq_length = model.max_seq_length
    overlong_profiles = []

    for row in profile_df.itertuples(index=False, name=None):
        user_id, user_profile = row
        token_count = len(
            tokenizer(
                user_profile,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
        )

        if token_count > max_seq_length:
            overlong_profiles.append(
                {
                    "userId": user_id,
                    "token_count": token_count,
                }
            )

    return overlong_profiles


# =========================================================
# 6. Encode user profiles one at a time.
# =========================================================
def main() -> None:
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Local model directory not found: {model_path.resolve()}"
        )

    if Path(REGENERATED_PROFILE_CSV).is_file():
        profile_df = load_merged_profiles()
    else:
        profile_df = load_profiles()



    if TEST_USER_NUM is not None:
        profile_df = profile_df.head(TEST_USER_NUM).copy()

    if profile_df.empty:
        raise ValueError("No valid user profiles to encode.")

    profile_df = extract_profile_summaries(profile_df)

    print("Loading all-MiniLM-L6-v2 from local storage...")
    model = SentenceTransformer(
        str(model_path),
        local_files_only=True,
    )

    embedding_dimension = model.get_sentence_embedding_dimension()
    if embedding_dimension != 384:
        raise ValueError(
            "Expected all-MiniLM-L6-v2 to produce 384 dimensions, "
            f"got {embedding_dimension}"
        )

    overlong_profiles = find_overlong_profiles(profile_df, model)
    if overlong_profiles:
        preview = overlong_profiles[:10]
        message = (
            f"{len(overlong_profiles)} updated profiles exceed "
            f"{model.max_seq_length} tokens. First 10: {preview}"
        )

        if REJECT_OVERLONG_PROFILES:
            raise ValueError(
                message
                + ". Stopping to avoid silent truncation. "
                "Shorten these profiles before retrying."
            )

        print("Warning: " + message + ". The model will truncate these profiles.")

    ordered_user_ids = (
        profile_df[USER_ID_COLUMN].astype(str).tolist()
    )
    embeddings = []
    total_users = len(profile_df)

    print(f"Users to encode: {total_users}")
    print(f"Maximum input tokens: {model.max_seq_length}")
    print(f"Embedding dimension: {embedding_dimension}")
    print(f"Device: {model.device}")
    print("Encoding user profiles one at a time...")
    print("=" * 80)

    for index, row in enumerate(
        profile_df.itertuples(index=False, name=None),
        start=1,
    ):
        user_id, user_profile = row
        # Encode one user per call.
        embedding = model.encode(
            user_profile,
            convert_to_numpy=True,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            show_progress_bar=False,
        )
        embedding = np.asarray(embedding, dtype=np.float32)

        expected_shape = (embedding_dimension,)
        if embedding.shape != expected_shape:
            raise ValueError(
                f"Unexpected embedding shape for user {user_id}: "
                f"got {embedding.shape}, expected {expected_shape}"
            )

        if not np.isfinite(embedding).all():
            raise ValueError(
                f"Embedding for user {user_id} contains NaN or infinity."
            )

        embeddings.append(embedding)
        print(f"[{index}/{total_users}] Encoded user {user_id}")

    # Keep user IDs aligned with embedding rows.
    # Store a two-dimensional float32 matrix and a one-dimensional string array.
    embedding_array = np.stack(
        embeddings,
        axis=0,
    ).astype(np.float32, copy=False)
    user_id_array = np.asarray(ordered_user_ids, dtype=str)

    expected_embedding_shape = (
        len(user_id_array),
        embedding_dimension,
    )
    if embedding_array.shape != expected_embedding_shape:
        raise ValueError(
            "Unexpected embedding matrix shape before saving: "
            f"got {embedding_array.shape}, "
            f"expected {expected_embedding_shape}"
        )

    atomic_save_npy(
        embedding_array,
        Path(EMBEDDING_OUTPUT),
    )
    atomic_save_npy(
        user_id_array,
        Path(USER_ID_OUTPUT),
    )

    print("=" * 80)
    print("Finished encoding all users.")
    print(f"User ID array shape: {user_id_array.shape}")
    print(f"User ID array dtype: {user_id_array.dtype}")
    print(f"Embedding matrix shape: {embedding_array.shape}")
    print(f"Embedding matrix dtype: {embedding_array.dtype}")
    print(f"Embeddings: {Path(EMBEDDING_OUTPUT).resolve()}")
    print(f"User IDs: {Path(USER_ID_OUTPUT).resolve()}")


if __name__ == "__main__":
    main()
