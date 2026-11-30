"""Encode real-item descriptions, saving one normalized vector per itemId."""

import os
from pathlib import Path

import numpy as np
import pandas as pd


dataset = "yelp"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / dataset
REAL_ITEM_CSV = DATA_DIR / "real_item_description.csv"
MODEL_PATH = BASE_DIR.parents[1] / "checkpoint"
EMBEDDING_OUTPUT = DATA_DIR / "real_item_semantic_embeddings.npy"
ITEM_ID_OUTPUT = DATA_DIR / "real_item_semantic_embeddings_item_ids.npy"

NORMALIZE_ITEM_EMBEDDINGS = True
TEST_ITEM_NUM = None
# Keep the same template when encoding pseudo-item descriptions for retrieval.
# The title is deliberately not concatenated: this script encodes descriptions.
ITEM_TEMPLATE = "Amazon Baby product title: {title}\nProduct description: {description}"


def atomic_save_npy(array: np.ndarray, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    with temp_path.open("wb") as file:
        np.save(file, array, allow_pickle=False)
    os.replace(temp_path, output_path)


def load_real_item_csv(csv_path: Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Real-item CSV not found: {csv_path.resolve()}")
    df = pd.read_csv(
        csv_path, usecols=["itemId", "title", "description"],
        dtype=str, keep_default_na=False,
    )
    # String dtype preserves leading zeros in catalog IDs.
    for column in ("itemId", "description"):
        df[column] = df[column].str.strip()
        invalid = df[column].eq("")
        if invalid.any():
            raise ValueError(f"Empty {column} in CSV records: {df.index[invalid].tolist()[:10]}")
    duplicates = df["itemId"].duplicated(keep=False)
    if duplicates.any():
        ids = df.loc[duplicates, "itemId"].unique().tolist()
        raise ValueError(f"Duplicate item IDs in real-item CSV: {ids[:10]}")
    return df.sort_values("itemId", kind="stable").reset_index(drop=True)


def format_item_description(title:str, description: str) -> str:
    return ITEM_TEMPLATE.format(title=title, description=description)


def main() -> None:
    if TEST_ITEM_NUM is not None and TEST_ITEM_NUM < 1:
        raise ValueError("TEST_ITEM_NUM must be positive or None.")
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"MiniLM model not found: {model_path.resolve()}")
    df = load_real_item_csv(REAL_ITEM_CSV)
    if TEST_ITEM_NUM is not None:
        df = df.head(TEST_ITEM_NUM).copy()
    if df.empty:
        raise ValueError("No real-item descriptions are available for encoding.")

    from sentence_transformers import SentenceTransformer

    print("Loading local all-MiniLM-L6-v2 model...")
    model = SentenceTransformer(str(model_path), local_files_only=True)
    dimension = model.get_sentence_embedding_dimension()
    if dimension != 384:
        raise ValueError(f"Expected 384-dimensional MiniLM vectors, received {dimension}.")

    # Unlike titles, descriptions may exceed the model's input limit. Do not
    # silently discard later factors, or alter the reference model's limit.
    # for row in df.itertuples(index=False):
    #     text = format_item_description(row.title, row.description)
    #     token_count = len(model.tokenizer.encode(text, add_special_tokens=True, truncation=False))
    #     if token_count > model.max_seq_length:
    #         raise ValueError(
    #             f"Item {row.itemId}: {token_count} tokens exceeds model.max_seq_length="
    #             f"{model.max_seq_length}. Shorten the description before encoding."
    #         )

    print(f"Items to encode: {len(df)}; dimension: {dimension}; device: {model.device}")
    embeddings = []
    for index, row in enumerate(df.itertuples(index=False), start=1):
        embedding = model.encode(
            format_item_description(row.title, row.description),
            convert_to_numpy=True,
            normalize_embeddings=NORMALIZE_ITEM_EMBEDDINGS,
            show_progress_bar=False,
        )
        embedding = np.asarray(embedding, dtype=np.float32)
        if embedding.shape != (dimension,) or not np.isfinite(embedding).all():
            raise ValueError(f"Item {row.itemId}: invalid embedding, shape={embedding.shape}.")
        if NORMALIZE_ITEM_EMBEDDINGS and not np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-5):
            raise ValueError(f"Item {row.itemId}: embedding is not unit-normalized.")
        embeddings.append(embedding)
        if index % 100 == 0 or index == len(df):
            print(f"[{index}/{len(df)}] items encoded")

    embedding_array = np.stack(embeddings, axis=0).astype(np.float32)
    item_id_array = np.asarray(df["itemId"].tolist(), dtype=str)
    atomic_save_npy(embedding_array, EMBEDDING_OUTPUT)
    atomic_save_npy(item_id_array, ITEM_ID_OUTPUT)
    print(f"Embeddings: {embedding_array.shape}, {embedding_array.dtype}")
    print(f"Item IDs: {item_id_array.shape}, {item_id_array.dtype}")
    print(f"Embedding file: {Path(EMBEDDING_OUTPUT).resolve()}")
    print(f"Item ID file: {Path(ITEM_ID_OUTPUT).resolve()}")


if __name__ == "__main__":
    main()
