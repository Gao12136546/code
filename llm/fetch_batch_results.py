"""Check a batch, download its results, and export item descriptions or user profiles to CSV.

Pass the submission record for the batch you want to check.
Each run queries the batch once and writes to batch_results/<batch_id>/ beside the input.
Detect paper, Steam, and Netflix prompts and export itemId,title,description or userId,user profiles.
Use --local-results-dir to export previously downloaded results offline.
Use --format raw to download the original files. This utility uses the Python standard library.
API reference: https://platform.qianwenai.com/docs/developer-guides/text-generation/batch
"""

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
DEFAULT_RECORD = (
    Path(__file__).resolve().parent
    /  "data" / "yelp"
    / "user_profiles_requests.batch.json"
)
TERMINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}
TITLE_PREFIXES = (
    "Paper title and abstract: ",
    "Steam game title: ",
    "Yelp business title:",
)
PROFILE_PREFIXES = (
    "The user's historical interactions with Steam",
    "The user's historical interactions with Netflix",
    "The user's historical interactions with Yelp businesses are listed below:"
)
# Supported formats: auto, item-description, user-profile, and raw.


def api_get(route: str, api_key: str):
    # Send the API key only to the configured endpoint.
    request = Request(BASE_URL + route,
                      headers={"Authorization": f"Bearer {api_key}"}, method="GET")
    try:
        return urlopen(request, timeout=30)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:2000]
        raise RuntimeError(f"Batch query or download failed with HTTP {error.code}: {detail}") from error


def get_batch(batch_id: str, api_key: str) -> dict:
    with api_get("/batches/" + quote(batch_id, safe=""), api_key) as response:
        return json.load(response)


def download_file(file_id: str, path: Path, api_key: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        with api_get("/files/" + quote(file_id, safe="") + "/content", api_key) as response:
            with temporary.open("wb") as target:
                shutil.copyfileobj(response, target)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path.name}, line {number}: invalid JSON.") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}, line {number}: expected an object.")
            yield row


def load_item_titles(input_path: Path) -> dict:
    """Recover titles from submitted requests so later CSV edits cannot change the mapping."""
    titles = {}
    for request in read_jsonl(input_path):
        item_id = request["custom_id"]
        if item_id in titles:
            raise ValueError(f"Duplicate custom_id in input: {item_id}")
        users = [m for m in request["body"]["messages"] if m["role"] == "user"]
        if len(users) != 1 or not isinstance(users[0]["content"], str):
            raise ValueError(f"Cannot parse the user prompt for item {item_id}.")
        text = users[0]["content"]
        prefix = next((p for p in TITLE_PREFIXES if text.startswith(p)), None)
        if prefix is None:
            raise ValueError(f"Item {item_id} has an unrecognized description prompt. Use --format raw.")
        # Preserve title whitespace, punctuation, and HTML entities.
        titles[item_id] = text[len(prefix):]
    return titles


def write_csv(path: Path, columns: list, rows: list) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)



def unwrap_content(content: str) -> tuple[str, bool]:
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Expected nonempty text in the response.")
    content = content.strip()
    if content.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?```", content, flags=re.DOTALL)
        if match is None:
            raise ValueError("Incomplete JSON code block or extra content.")
        return match.group(1).strip(), True
    return content, False


def parse_model_object(content: str) -> tuple[dict, str]:
    """Repair formatting while preserving the returned fields and content."""
    # Preserve LaTeX commands, including backslashes that JSON could interpret as escapes.
    candidate = re.sub(
        r"\$[^$]*\$",
        lambda match: re.sub(r"(?<!\\)\\([A-Za-z]+)",
                             lambda command: "\\" + command.group(0), match.group(0)),
        content,
    )
    # Escape invalid backslashes while preserving valid JSON escapes.
    candidate = re.sub(
        r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
        lambda match: "\\\\" if match.group(0) == "\\" else match.group(0),
        candidate,
    )
    try:
        parsed = json.loads(candidate)
        method = "json" if candidate == content else "repaired-json"
    except json.JSONDecodeError as error:
        # Accept Python dictionary syntax such as single quotes and trailing commas.
        try:
            parsed = ast.literal_eval(candidate)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            raise ValueError(f"Cannot parse model output as JSON: {error}") from error
        method = "literal-json"
    if not isinstance(parsed, dict):
        raise ValueError("Model JSON must be an object.")
    return parsed, method


def parse_description(content: str) -> tuple[str, str]:
    content, fenced = unwrap_content(content)
    if fenced or content.startswith(("{", "[")):
        parsed, method = parse_model_object(content)
        description = parsed.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Expected a nonempty description string.")
        return description, method
    # Preserve the full text when descriptions contain quoted titles.
    if content in ("null", "true", "false") or re.fullmatch(r"-?\d+(?:\.\d+)?", content):
        raise ValueError("The model returned a scalar instead of description text.")
    return content, "plain-text"


def parse_user_profile(content: str) -> tuple[str, str]:
    content, _ = unwrap_content(content)
    parsed, method = parse_model_object(content)
    for key in ("summarization", "reasoning"):
        if not isinstance(parsed.get(key), str) or not parsed[key].strip():
            raise ValueError(f"Missing or empty string field: {key}")
    return json.dumps(parsed, ensure_ascii=False), method


def export_item_descriptions(titles: dict, result_path: Path, error_path: Path,
                             output_dir: Path) -> dict:
    descriptions = {}
    parse_methods = {}
    failures = {}
    seen = set()
    for path in (result_path, error_path):
        if not path.exists():
            continue
        for row in read_jsonl(path):
            item_id = row.get("custom_id")
            if item_id not in titles:
                raise ValueError(f"Unknown custom_id in results: {item_id!r}. Export stopped.")
            if item_id in seen:
                raise ValueError(f"Duplicate custom_id in results: {item_id!r}. Export stopped.")
            seen.add(item_id)
            try:
                if row.get("error"):
                    raise ValueError(json.dumps(row["error"], ensure_ascii=False))
                response = row.get("response") or {}
                if response.get("status_code") != 200:
                    raise ValueError(f"HTTP {response.get('status_code')}: "
                                     + json.dumps(response.get("body"), ensure_ascii=False))
                choice = response["body"]["choices"][0]
                if choice.get("finish_reason") not in (None, "stop"):
                    raise ValueError(f"Generation ended with finish_reason={choice['finish_reason']}")
                content = choice["message"]["content"]
                description, method = parse_description(content)
                parse_methods[method] = parse_methods.get(method, 0) + 1
                descriptions[item_id] = description
            except (ValueError, KeyError, IndexError, TypeError) as error:
                failures[item_id] = str(error)
    for item_id in titles:
        if item_id not in seen:
            failures[item_id] = "Request missing from the results. No replacement was generated."

    # Sort by string itemId and save descriptions as plain text.
    rows = [{"itemId": i, "title": titles[i], "description": descriptions[i]}
            for i in sorted(descriptions)]
    failed_rows = [{"itemId": i, "title": titles[i], "error": failures[i]}
                   for i in sorted(failures)]
    write_csv(output_dir / "real_item_description.csv", ["itemId", "title", "description"], rows)
    write_csv(output_dir / "real_item_description_failed.csv", ["itemId", "title", "error"], failed_rows)
    summary = {"expected": len(titles), "saved": len(rows), "failed_or_missing": len(failed_rows),
               "over_100_words": sum(len(r["description"].split()) > 100 for r in rows),
               "parse_methods": parse_methods}
    write_json(output_dir / "export_summary.json", summary)
    return summary


def detect_output_format(input_path: Path) -> str:
    formats = set()
    for request in read_jsonl(input_path):
        users = [m for m in request["body"]["messages"] if m["role"] == "user"]
        if len(users) != 1 or not isinstance(users[0]["content"], str):
            raise ValueError("Cannot identify the request type. Use --format raw.")
        content = users[0]["content"]
        if content.startswith(TITLE_PREFIXES):
            formats.add("item-description")
        elif content.startswith(PROFILE_PREFIXES):
            formats.add("user-profile")
        else:
            raise ValueError("Cannot identify the request type. Use --format raw.")
    if len(formats) != 1:
        raise ValueError("Empty input or mixed request types. Use --format raw.")
    return formats.pop()


def export_user_profiles(input_path: Path, result_path: Path, error_path: Path,
                         output_dir: Path) -> dict:
    # Export profiles in the original request order.
    ordered_ids = [r["custom_id"] for r in read_jsonl(input_path)]
    if len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("Duplicate userId in input.")
    expected = set(ordered_ids)
    profiles, failures, seen = {}, {}, set()
    parse_methods = {}
    for path in (result_path, error_path):
        if not path.exists():
            continue
        for row in read_jsonl(path):
            user_id = row.get("custom_id")
            if user_id not in expected or user_id in seen:
                raise ValueError(f"Unknown or duplicate userId in results: {user_id!r}")
            seen.add(user_id)
            try:
                if row.get("error"):
                    raise ValueError(json.dumps(row["error"], ensure_ascii=False))
                response = row.get("response") or {}
                if response.get("status_code") != 200:
                    raise ValueError(f"HTTP {response.get('status_code')}: "
                                     + json.dumps(response.get("body"), ensure_ascii=False))
                choice = response["body"]["choices"][0]
                if choice.get("finish_reason") not in (None, "stop"):
                    raise ValueError(f"Generation ended with finish_reason={choice['finish_reason']}")
                profile = choice["message"]["content"]
                profiles[user_id], method = parse_user_profile(profile)
                parse_methods[method] = parse_methods.get(method, 0) + 1
            except (ValueError, KeyError, IndexError, TypeError) as error:
                failures[user_id] = str(error)
    for user_id in ordered_ids:
        if user_id not in seen:
            failures[user_id] = "Request missing from the results. No replacement was generated."
    rows = [{"userId": i, "user profiles": profiles[i]} for i in ordered_ids if i in profiles]
    failed_rows = [{"userId": i, "error": failures[i]} for i in ordered_ids if i in failures]
    write_csv(output_dir / "user_profiles.csv", ["userId", "user profiles"], rows)
    write_csv(output_dir / "user_profiles_failed.csv", ["userId", "error"], failed_rows)
    summary = {"expected": len(ordered_ids), "saved": len(rows),
               "failed_or_missing": len(failed_rows), "parse_methods": parse_methods}
    write_json(output_dir / "export_summary.json", summary)
    return summary


def query_and_save(record: dict, input_path: Path, output_dir: Path,
                   api_key: str, output_format: str) -> dict:
    if output_format == "auto":
        output_format = detect_output_format(input_path)
    batch = get_batch(record["batch_id"], api_key)
    if batch.get("id") != record["batch_id"]:
        raise ValueError("The returned batch ID differs from the submission record.")
    if batch.get("input_file_id") != record["input_file_id"]:
        raise ValueError("The returned input file ID differs from the submission record.")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "status.json", {
        "queried_at": datetime.now(timezone.utc).isoformat(),
        "record": record, "batch": batch,
    })
    print(f"Batch ID: {batch['id']}, status: {batch['status']}")
    print("Request counts: " + json.dumps(batch.get("request_counts"), ensure_ascii=False))
    if batch["status"] not in TERMINAL_STATUSES:
        print("Batch still running. Status saved. Run again later.")
        return batch

    result_path = output_dir / "result.jsonl"
    error_path = output_dir / "errors.jsonl"
    for key, path in (("output_file_id", result_path), ("error_file_id", error_path)):
        if batch.get(key):
            download_file(batch[key], path, api_key)
            print(f"Saved: {path}")
        elif path.exists():
            raise ValueError(f"Batch has no {key}, but {path.name} already exists. Use a new directory.")
    if batch.get("errors"):
        print("Batch errors: " + json.dumps(batch["errors"], ensure_ascii=False))
    if output_format == "item-description" and (batch.get("output_file_id") or batch.get("error_file_id")):
        summary = export_item_descriptions(load_item_titles(input_path), result_path, error_path, output_dir)
        print("Export summary: " + json.dumps(summary, ensure_ascii=False))
        print(f"CSV: {output_dir / 'real_item_description.csv'}")
    if output_format == "user-profile" and (batch.get("output_file_id") or batch.get("error_file_id")):
        summary = export_user_profiles(input_path, result_path, error_path, output_dir)
        print("Export summary: " + json.dumps(summary, ensure_ascii=False))
        print(f"CSV: {output_dir / 'user_profiles.csv'}")
    if batch["status"] != "completed":
        print("Batch did not complete successfully. Any available partial results have been saved.")
    return batch



def export_local_results(input_path: Path, results_dir: Path, output_dir: Path,
                         output_format: str) -> dict:
    if output_format == "raw":
        raise ValueError("Offline export requires auto, item-description, or user-profile format.")
    if output_format == "auto":
        output_format = detect_output_format(input_path)
    result_path = results_dir / "result.jsonl"
    error_path = results_dir / "errors.jsonl"
    if not result_path.is_file() and not error_path.is_file():
        raise FileNotFoundError("The directory contains neither result.jsonl nor errors.jsonl.")
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_format == "item-description":
        return export_item_descriptions(load_item_titles(input_path), result_path, error_path, output_dir)
    return export_user_profiles(input_path, result_path, error_path, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", nargs="?", type=Path, default=DEFAULT_RECORD,
                        help="The .batch.json record saved by submit_batch_requests.py")
    parser.add_argument("--input-jsonl", type=Path, help="New location of the original input JSONL if moved")
    parser.add_argument("--output-dir", type=Path, help="Output directory (defaults to a separate directory for each batch ID)")
    parser.add_argument("--format", choices=["auto", "item-description", "user-profile", "raw"],
                        default="auto", help="Detect the prompt type automatically or use raw to download the original files")
    parser.add_argument("--local-results-dir", type=Path,
                        help="Export downloaded result.jsonl/errors.jsonl offline (default output: reexport in that directory)")
    args = parser.parse_args()
    try:
        record = json.loads(args.record.read_text(encoding="utf-8"))
        batch_id = record.get("batch_id")
        if not isinstance(batch_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", batch_id):
            raise ValueError("Missing or invalid batch_id in the submission record.")
        if record.get("base_url") != BASE_URL:
            raise ValueError("Submission record belongs to a different API endpoint.")
        input_path = (args.input_jsonl or Path(record["jsonl_path"])).resolve()
        if hashlib.sha256(input_path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("The input JSONL differs from the submitted file and cannot be matched to the results.")
        default_output = (args.local_results_dir / "reexport" if args.local_results_dir
                          else input_path.parent / "batch_results" / batch_id)
        output_dir = (args.output_dir or default_output).resolve()
        if output_dir in {input_path.parent, args.record.resolve().parent}:
            raise ValueError("Use a separate output directory to protect existing data and input files.")
        if args.local_results_dir:
            results_dir = args.local_results_dir.resolve()
            if results_dir == output_dir:
                raise ValueError("Use a separate output directory to preserve the previous offline export.")
            summary = export_local_results(input_path, results_dir, output_dir, args.format)
            print("Offline export summary: " + json.dumps(summary, ensure_ascii=False))
            print(f"Output directory: {output_dir}")
            return
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("Set the DASHSCOPE_API_KEY environment variable first.")
        query_and_save(record, input_path, output_dir, api_key, args.format)
    except Exception as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
