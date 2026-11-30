"""Build batch JSONL requests for user profiles.

Reuse the original history preparation and prompts.
Generate item descriptions first and pass their CSV with --item-descriptions.
Submit: submit_batch_requests.py <path to user_profiles_requests.jsonl>
Check results: fetch_batch_results.py <path to user_profiles_requests.batch.json>
"""

import argparse
import html
import json
import os
from pathlib import Path

import pandas as pd


DATASETS = "yelp"
DATA_DIR = Path(__file__).resolve().parent / "data" / DATASETS
RATINGS_FILE = DATA_DIR / "ratings.dat"
ITEM_DESCRIPTION_CSV = DATA_DIR / "real_item_description.csv"
OUTPUT_CSV = DATA_DIR / "user_profiles.csv"
OUTPUT_JSONL = DATA_DIR / "user_profiles_requests.jsonl"
MODEL_NAME = "qwen3.8-flash"
ENABLE_THINKING = False
THINKING_BUDGET = 1024
TEST_USER_NUM = None
START_HEAD = True
BATCH_ENDPOINT = "/v1/chat/completions"
MAX_BATCH_REQUESTS = 50_000
MAX_BATCH_LINE_BYTES = 1024 * 1024
MAX_BATCH_FILE_BYTES = 500 * 1024 * 1024


def load_user_histories(ratings_path: Path, item_description_path: Path) -> pd.DataFrame:
    """Read a headerless ratings.dat with columns userId,itemId,rating,timestamp."""
    ratings = pd.read_csv(
        ratings_path,
        header=None,
        names=["userId", "itemId", "rating", "timestamp"],
        dtype={"userId": str, "itemId": str},
    )
    if ratings[["userId", "itemId", "timestamp"]].isna().any().any():
        raise ValueError("ratings.dat contains a missing userId, itemId, or timestamp.")
    ratings["timestamp"] = pd.to_numeric(ratings["timestamp"], errors="raise")

    # Split before sorting, filtering titles, or joining item metadata to match training.
    # Break timestamp ties by using the first interaction in file order as the test item.
    ratings["rank_latest"] = ratings.groupby(["userId"])["timestamp"].rank(
        method="first", ascending=False
    )
    test = ratings[ratings["rank_latest"] == 1]
    train = ratings[ratings["rank_latest"] >= 2].copy()

    items = pd.read_csv(
        item_description_path,
        usecols=["itemId", "title", "description"],
        dtype={"itemId": str, "title": str, "description": str},
    )
    if items["itemId"].isna().any() or items["itemId"].duplicated().any():
        raise ValueError("real_item_description.csv requires unique, nonempty itemId values.")
    history = train.merge(items, on="itemId", how="left", validate="many_to_one", sort=False)
    for column in ("title", "description"):
        history[column] = history[column].fillna("").map(
            lambda value: html.unescape(str(value)).strip()
        )
    missing = history[(history["title"] == "") | (history["description"] == "")]
    if not missing.empty:
        print(f"Skipped {len(missing)} training interactions with missing titles or descriptions across {missing['itemId'].nunique()} items.")
        history = history.drop(index=missing.index)

    history = history.sort_values(["userId", "timestamp"], kind="stable")
    rows = [
        {"userId": user_id, "history_items": group[["itemId", "title", "description"]].to_dict("records")}
        for user_id, group in history.groupby("userId", sort=False)
    ]
    print(f"Total interactions: {len(ratings)}, held out: {len(test)}, training: {len(train)}")
    print(f"Users with no usable history after filtering: {ratings['userId'].nunique() - len(rows)}")
    return pd.DataFrame(rows, columns=["userId", "history_items"])


def build_user_history(history_items: list[dict]) -> str:
    return json.dumps(
        [{"title": item["title"], "description": item["description"]} for item in history_items],
        ensure_ascii=False,
        indent=2,
    )


def build_system_prompt():
    return  """
You will serve as an assistant to help me analyze the types and characteristics of Yelp businesses that a specific user prefers.

I will provide you with information about Yelp businesses that the user has historically interacted with.

Input Guidance:

1. Each interacted business will be described in JSON format and will contain the following attributes:

{
"title": "Yelp business title; if there is no title, this value will be 'None'",
"description": "A description of the Yelp business; if there is no description, this value will be 'None'"
}

Output Guidance:

1. Please output information only according to the following JSON structure, and do not output anything outside the JSON:

{
"summarization": "Summarize the types and characteristics of Yelp businesses that the user prefers",
"reasoning": "Based on the titles and descriptions of the input businesses, explain the reasons for reaching this summary"
}

2. Please ensure that "summarization" and "reasoning" do not exceed 100 and 150 English words, respectively.

3. Avoid uncertain expressions such as "may", "might", "seem", "likely", or similar terms. State user preferences and reasoning directly based on the historical interactions.
    """.strip()


def build_profile_prompt(user_history: str) -> str:
    return f"""
The user's historical interactions with Yelp businesses are listed below:

{user_history}
""".strip()


def load_existing_results() -> dict[str, str]:
    output_path = Path(OUTPUT_CSV)

    if START_HEAD or not output_path.exists():
        return {}

    existing_df = pd.read_csv(
        output_path,
        usecols=["userId", "user profiles"],
        dtype={
            "userId": str,
            "user profiles": str,
        },
    )

    existing_df = existing_df.dropna(
        subset=["userId", "user profiles"]
    )

    result_map = {
        str(row["userId"]): str(row["user profiles"])
        for _, row in existing_df.iterrows()
        if str(row["user profiles"]).strip()
    }

    return result_map


def build_batch_request(user_id: str, history_items: list[dict]) -> dict:
    user_history = build_user_history(history_items)
    body = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": build_profile_prompt(user_history)},
        ],
        "enable_thinking": ENABLE_THINKING,
    }
    if ENABLE_THINKING:
        body["thinking_budget"] = THINKING_BUDGET
    # Leave temperature, max_tokens, and response_format at the API defaults.
    return {"custom_id": user_id, "method": "POST", "url": BATCH_ENDPOINT, "body": body}


def atomic_write_jsonl(pending_rows: list, output_path: Path) -> None:
    if len(pending_rows) > MAX_BATCH_REQUESTS:
        raise ValueError("More than 50,000 user requests. Split the input into separate batches.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    seen = set()
    total_bytes = 0
    try:
        with temporary.open("wb") as target:
            for row in pending_rows:
                user_id = str(row["userId"])
                if not user_id or len(user_id) > 256 or user_id in seen:
                    raise ValueError(f"Invalid or duplicate batch custom_id: {user_id!r}")
                seen.add(user_id)
                line = (json.dumps(build_batch_request(user_id, row["history_items"]),
                                   ensure_ascii=False) + "\n").encode("utf-8")
                if len(line) > MAX_BATCH_LINE_BYTES:
                    raise ValueError(f"The complete history for user {user_id} exceeds the 1 MB request limit.")
                total_bytes += len(line)
                if total_bytes > MAX_BATCH_FILE_BYTES:
                    raise ValueError("JSONL exceeds 500 MB. Split it into separate batches.")
                target.write(line)
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    # Select target users and skip completed profiles when resuming.
    df = load_user_histories(RATINGS_FILE, ITEM_DESCRIPTION_CSV)
    if TEST_USER_NUM is not None:
        target_df = df.head(TEST_USER_NUM).copy()
    else:
        target_df = df.copy()
    target_df = target_df.reset_index(drop=True)
    if target_df.empty:
        raise ValueError("No training histories remain after excluding test interactions.")
    ordered_user_ids = target_df["userId"].astype(str).tolist()
    result_map = load_existing_results()
    pending_rows = [
        row
        for _, row in target_df.iterrows()
        if str(row["userId"]) not in result_map
    ]
    print(f"Target users: {len(ordered_user_ids)}")
    print(f"Completed users: {len(result_map)}")
    print(f"Pending users: {len(pending_rows)}")
    print(f"Model: {MODEL_NAME}, thinking enabled: {ENABLE_THINKING}")
    atomic_write_jsonl(pending_rows, OUTPUT_JSONL)
    print(f"JSONL: {OUTPUT_JSONL}")
    if not pending_rows:
        print("All target users have profiles. The output JSONL is empty and should not be submitted.")


def cli() -> None:
    global DATA_DIR, RATINGS_FILE, ITEM_DESCRIPTION_CSV, OUTPUT_CSV, OUTPUT_JSONL
    global MODEL_NAME, TEST_USER_NUM, START_HEAD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Dataset directory containing ratings and item descriptions")
    parser.add_argument("--item-descriptions", type=Path, help="real_item_description.csv exported from the item description batch")
    parser.add_argument("--output", type=Path, help="Output JSONL path (default: user_profiles_requests.jsonl in the data directory)")
    parser.add_argument("--model", default=MODEL_NAME, help="Model to use for all requests")
    parser.add_argument("--test-user-num", type=int, default=TEST_USER_NUM, help="Limit processing to the first N users")
    parser.add_argument("--resume", action="store_true", help="Read user_profiles.csv and skip users with existing profiles")
    args = parser.parse_args()
    if args.data_dir is not None:
        DATA_DIR = args.data_dir.resolve()
        RATINGS_FILE = DATA_DIR / "ratings.dat"
        ITEM_DESCRIPTION_CSV = DATA_DIR / "real_item_description.csv"
        OUTPUT_CSV = DATA_DIR / "user_profiles.csv"
        OUTPUT_JSONL = DATA_DIR / "user_profiles_requests.jsonl"
    if args.item_descriptions is not None:
        ITEM_DESCRIPTION_CSV = args.item_descriptions.resolve()
    if args.output is not None:
        OUTPUT_JSONL = args.output.resolve()
    MODEL_NAME = args.model
    TEST_USER_NUM = args.test_user_num
    if args.resume:
        START_HEAD = False
    input_paths = {Path(RATINGS_FILE).resolve(), Path(ITEM_DESCRIPTION_CSV).resolve(), Path(OUTPUT_CSV).resolve()}
    if Path(OUTPUT_JSONL).resolve() in input_paths:
        parser.error("The output JSONL path must differ from the source data and existing CSV files.")
    try:
        main()
    except Exception as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    cli()
