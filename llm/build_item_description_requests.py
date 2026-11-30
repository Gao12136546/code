"""Build batch JSONL requests for item descriptions.

Reuse the original data processing, resume filters, prompts, and model settings.
Write requests to data/<dataset>/real_item_description_requests.jsonl.
"""

import json
import os
from pathlib import Path

import pandas as pd


dataset = "yelp"
MODEL_NAME = "qwen3.8-flash"
ENABLE_THINKING = False
THINKING_BUDGET = 1024

DATA_DIR = Path(__file__).resolve().parent / "data" / dataset
RATINGS_WITH_TITLE_FILE = DATA_DIR / "ratings_with_title.csv"
# Read existing results to skip completed items when resuming.
OUTPUT_CSV = DATA_DIR / "real_item_description.csv"
OUTPUT_JSONL = DATA_DIR / "real_item_description_requests.jsonl"
TEST_ITEM_NUM = None  # Set to 10 for a small run; None processes all items.
START_HEAD = False

BATCH_ENDPOINT = "/v1/chat/completions"
MAX_BATCH_REQUESTS = 50_000
MAX_BATCH_FILE_BYTES = 500 * 1024 * 1024
MAX_BATCH_LINE_BYTES = 1024 * 1024


def load_ratings_with_title():
    df = pd.read_csv(RATINGS_WITH_TITLE_FILE, usecols=["itemId", "title"],
                     dtype=str, keep_default_na=False)
    valid = (df["itemId"].str.strip().ne("") & df["title"].str.strip().ne("")
             & df["title"].str.strip().ne("Unknown Title"))
    item_title = df[valid].copy()
    item_title = item_title.drop_duplicates(subset=["itemId"],keep="first")
    item_title = item_title.sort_values("itemId", kind="stable")
    # Preserve original titles, including punctuation and HTML entities.
    item_title = dict(zip(item_title["itemId"],item_title["title"]))
    return item_title


def build_system_prompt():
    return """
You will act as an expert in Yelp businesses to help me generate a description for a business. I will provide you with the title of this business, which combines its name and categories. Please combine the input title with your extensive world knowledge to generate a truthful, reliable, and semantically informative business description.

Input Guidance:
The title of this business is: {title}

Output Guidance:
1. Combine the title with world knowledge to infer reasonable business attributes, and generate a concise and informative description based on the inferred attributes. Use world knowledge to enrich the semantic meaning of the business rather than to assume specific features that are merely common among similar businesses. Do not treat typical attributes of a business category as attributes of the given business unless they can be reasonably supported by the title.

{"description": "A summarization of this Yelp business"}

2. Please ensure that the description does not exceed 100 English words.

3.If an inferred attribute is uncertain, omit it from the description rather than expressing it with uncertain terms such as "likely", "may", "might", "typically", or "possibly".
""".strip()


def build_user_prompt(item_title: str):
    return f"Yelp business title: {item_title}"


def parse_description(output: str) -> str:
    if not isinstance(output, str) or not output.strip():
        raise ValueError("The model returned an empty description.")
    output = output.strip()
    output = json.loads(output)
    print(output)
    if 'description' not in output:
        raise ValueError("Output don't have description.")
    description = output['description']
    return description


def load_existing_results() -> dict[str, dict[str, str]]:
    if START_HEAD or not Path(OUTPUT_CSV).exists():
        return {}
    df = pd.read_csv(OUTPUT_CSV, usecols=["itemId", "title", "description"],
                     dtype=str, keep_default_na=False)
    results = {}
    for row in df.to_dict("records"):
        if not row["itemId"].strip() or not row["title"].strip():
            continue
        try:
            description = parse_description(row["description"])
        except ValueError:
            continue
        results[row["itemId"]] = {"title": row["title"], "description": description}
    return results


def build_batch_request(item_id: str, item_title: str) -> dict:
    body = {
        "model": MODEL_NAME,
        "messages": [
            # Use plain text for the batch prompt.
            # The batch endpoint does not use the real-time cache_control option.
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": build_user_prompt(item_title)},
        ],
        "enable_thinking": ENABLE_THINKING,
    }
    if ENABLE_THINKING:
        body["thinking_budget"] = THINKING_BUDGET
    # Leave temperature, max_tokens, and response_format at the API defaults.
    return {
        "custom_id": item_id,
        "method": "POST",
        "url": BATCH_ENDPOINT,
        "body": body,
    }


def atomic_write_jsonl(pending_rows, output_path: Path) -> None:
    """Write one request per item in input order and reject oversized batches."""
    if len(pending_rows) > MAX_BATCH_REQUESTS:
        raise ValueError(
            f"Pending requests ({len(pending_rows)}) exceed the per-file "
            f"Batch limit ({MAX_BATCH_REQUESTS}); split into multiple files."
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    total_bytes = 0
    seen_ids = set()
    try:
        with temp_path.open("wb") as output:
            for item_id, title in pending_rows:
                if not item_id or len(item_id) > 256 or item_id in seen_ids:
                    raise ValueError(f"Invalid or duplicate Batch custom_id: {item_id!r}")
                seen_ids.add(item_id)
                line = (json.dumps(build_batch_request(item_id, title),
                                   ensure_ascii=False) + "\n").encode("utf-8")
                if len(line) > MAX_BATCH_LINE_BYTES:
                    raise ValueError(f"Batch request for item {item_id!r} exceeds 1 MB.")
                total_bytes += len(line)
                if total_bytes > MAX_BATCH_FILE_BYTES:
                    raise ValueError("Batch JSONL exceeds 500 MB; split into multiple files.")
                output.write(line)
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main():
    item_titles = load_ratings_with_title()
    targets = list(item_titles.items())
    if TEST_ITEM_NUM is not None:
        targets = targets[:TEST_ITEM_NUM]
    result_map = load_existing_results()
    pending_rows = [(item_id, title) for item_id, title in targets
                    if item_id not in result_map or result_map[item_id]["title"] != title]
    print(f"Unique items: {len(item_titles)}; target: {len(targets)}; pending: {len(pending_rows)}")
    # Write an empty file when no items are pending so stale requests cannot be submitted.
    atomic_write_jsonl(pending_rows, OUTPUT_JSONL)
    print(f"Requests: {len(pending_rows)}; JSONL: {OUTPUT_JSONL}")
    if not pending_rows:
        print("No pending items; do not submit this empty JSONL file.")


if __name__ == "__main__":
    main()
