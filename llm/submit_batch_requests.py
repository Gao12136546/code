"""Validate batch JSONL, upload the file, submit the job, and save its IDs.

API reference:
https://platform.qianwenai.com/docs/developer-guides/text-generation/batch
https://platform.qianwenai.com/docs/api-reference/platform-api/batch/create-batch

Pass a JSONL path to override the default item description batch.
Use --check-only for offline validation without the SDK or an API key.
"""

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
ENDPOINT = "/v1/chat/completions"
# ENDPOINT = "/v1/chat/ds-test"
DEFAULT_JSONL = (
    Path(__file__).resolve().parent
    /"data" / "yelp"
    / "user_profiles_requests.jsonl"
)
COMPLETION_WINDOW = "24h"


def inspect_jsonl(path: Path) -> dict:
    """Validate request format while preserving the source file and generation settings."""
    if not path.is_file():
        raise ValueError(f"JSONL file not found: {path}")
    if path.stat().st_size > 500 * 1024 * 1024:
        raise ValueError("JSONL exceeds 500 MB. Split it into separate batches.")
    ids = set()
    model = None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for number, line in enumerate(source, 1):
            digest.update(line)
            if number > 50_000:
                raise ValueError("More than 50,000 requests. Split the input into separate batches.")
            if len(line) > 1024 * 1024:
                raise ValueError(f"Line {number} exceeds 1 MB.")
            try:
                request = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeError) as error:
                raise ValueError(f"Line {number} is not valid UTF-8 JSON: {error}") from error
            if not isinstance(request, dict):
                raise ValueError(f"Line {number} must contain a JSON object.")
            item_id = request.get("custom_id")
            if not isinstance(item_id, str) or not 0 < len(item_id) <= 256:
                raise ValueError(f"Line {number}: custom_id must be a string of 1 to 256 characters.")
            if item_id in ids:
                raise ValueError(f"Line {number}: duplicate custom_id {item_id!r}")
            ids.add(item_id)
            if request.get("method") != "POST" or request.get("url") != ENDPOINT:
                raise ValueError(f"Line {number} must use POST and {ENDPOINT}.")
            body = request.get("body")
            if not isinstance(body, dict):
                raise ValueError(f"Line {number} must contain a body object.")
            current_model = body.get("model")
            if not isinstance(current_model, str) or not current_model.strip():
                raise ValueError(f"Line {number} lacks a valid model.")
            if model is not None and current_model != model:
                raise ValueError(f"Line {number}: all requests in a file must use the same model.")
            model = current_model
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"Line {number}: messages must be a nonempty list.")
            if any(not isinstance(m, dict) or not isinstance(m.get("content"), str)
                   or m.get("role") not in {"system", "user", "assistant"}
                   for m in messages):
                raise ValueError(f"Line {number}: messages must have valid roles and text content.")
            if not any(m["role"] == "user" for m in messages):
                raise ValueError(f"Line {number} is missing a user message.")
            if "extra_body" in body:
                raise ValueError(f"Line {number}: put extra_body parameters directly in body.")
            if body.get("stream"):
                raise ValueError(f"Line {number}: streaming is unavailable for batch requests.")
    if not ids:
        raise ValueError("The JSONL file contains no requests.")
    return {"request_count": len(ids), "model": model, "sha256": digest.hexdigest()}


def save_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def submit_batch(client, jsonl_path: Path, record_path: Path, info: dict,
                 completion_window: str, name: str) -> dict:
    """Save upload IDs immediately and reuse submission records to avoid duplicate paid jobs."""
    identity = {
        "jsonl_path": str(jsonl_path), "sha256": info["sha256"],
        "base_url": BASE_URL, "endpoint": ENDPOINT,
        "completion_window": completion_window,
    }
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if any(record.get(key) != value for key, value in identity.items()):
            raise ValueError("The existing record differs from this input or configuration. Use --record to select a new path.")
        if record.get("batch_id"):
            print(f"File already submitted as batch {record['batch_id']}.")
            return record
        if record.get("stage") in {"uploading", "creating"}:
            raise ValueError(
                f"Previous run stopped during {record['stage']}. The remote resource may already exist. "
                "Check the platform before retrying. Known IDs are in the submission record."
            )
    else:
        record = {**identity, **info, "stage": "ready",
                  "record_created_at": datetime.now(timezone.utc).isoformat()}
        # Verify that the record is writable before using the network.
        save_record(record_path, record)

    if not record.get("input_file_id"):
        record["stage"] = "uploading"
        save_record(record_path, record)
        with jsonl_path.open("rb") as source:
            uploaded = client.files.create(file=source, purpose="batch")
        print(f"Input file ID: {uploaded.id}")
        record.update(input_file_id=uploaded.id, stage="uploaded")
        save_record(record_path, record)

    record["stage"] = "creating"
    save_record(record_path, record)
    batch = client.batches.create(
        input_file_id=record["input_file_id"],
        endpoint=ENDPOINT,
        completion_window=completion_window,
        metadata={"ds_name": name},
    )
    print(f"Batch ID: {batch.id}")
    print(f"Status at submission: {batch.status}")
    record.update(batch_id=batch.id, stage="submitted", status=batch.status,
                  submitted_at=datetime.now(timezone.utc).isoformat())
    save_record(record_path, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", nargs="?", type=Path, default=DEFAULT_JSONL,
                        help="Path to the input JSONL (defaults to the configured item description file)")
    parser.add_argument("--record", type=Path,
                        help="Submission record path (defaults to .batch.json next to the input file)")
    parser.add_argument("--name", help="Job name on the platform (up to 100 characters)")
    parser.add_argument("--completion-window", default=COMPLETION_WINDOW,
                        help="Maximum completion window, 24h to 336h or 1d to 14d")
    parser.add_argument("--check-only", action="store_true", help="Validate the file without uploading it or submitting a job")
    args = parser.parse_args()
    try:
        match = re.fullmatch(r"([1-9][0-9]*)([hd])", args.completion_window)
        hours = int(match[1]) * (24 if match[2] == "d" else 1) if match else 0
        if not 24 <= hours <= 336:
            raise ValueError("completion-window must be 24 to 336 hours or 1 to 14 days.")
        jsonl_path = args.jsonl.resolve()
        record_path = (args.record or jsonl_path.with_suffix(".batch.json")).resolve()
        if record_path == jsonl_path:
            raise ValueError("The submission record and input JSONL must have different paths.")
        name = args.name if args.name is not None else jsonl_path.stem[:100]
        if not name.strip() or len(name) > 100:
            raise ValueError("The job name must be 1 to 100 characters long.")
        info = inspect_jsonl(jsonl_path)
        print(f"Input file: {jsonl_path}")
        print(f"Validated {info['request_count']} requests for model {info['model']}")
        if args.check_only:
            return
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("Set the DASHSCOPE_API_KEY environment variable first.")
        try:
            from openai import OpenAI
        except ImportError as error:
            raise ValueError("Install the SDK with python -m pip install -U openai") from error
        # A failed submission may already have created a paid job, so do not retry automatically.
        client = OpenAI(api_key=api_key, base_url=BASE_URL, max_retries=0, timeout=120.0)
        with client:
            submit_batch(client, jsonl_path, record_path, info, args.completion_window, name)
        print(f"Submission record: {record_path}")
    except Exception as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
