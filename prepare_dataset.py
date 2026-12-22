#!/usr/bin/env python3
"""
Validates raw_dataset.jsonl and splits it into
data/train.jsonl (80%), data/valid.jsonl (10%), and data/test.jsonl (10%).
"""

import json
import random
import sys
from pathlib import Path

RAW_FILE = Path("raw_dataset.jsonl")
OUT_DIR = Path("data")
SEED = 42
ALLOWED_ROLES = {"system", "user", "assistant"}
WARN_CHAR_LENGTH = 3500


def validate_record(obj: dict, line_num: int) -> list[str]:
    errors = []
    if not isinstance(obj, dict) or "messages" not in obj:
        return [f"Line {line_num}: Missing top-level 'messages' key."]

    messages = obj["messages"]
    if not isinstance(messages, list) or len(messages) < 2:
        return [f"Line {line_num}: 'messages' must be a list with at least 2 turns."]

    roles = []
    total_chars = 0
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            errors.append(f"Line {line_num}, msg {idx}: Not a JSON object.")
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role not in ALLOWED_ROLES:
            errors.append(f"Line {line_num}, msg {idx}: Invalid role '{role}'.")
        if not isinstance(content, str) or not content.strip():
            errors.append(f"Line {line_num}, msg {idx}: Empty or non-string 'content'.")
        else:
            total_chars += len(content)
        roles.append(role)

    if roles[-1] != "assistant":
        errors.append(f"Line {line_num}: Final turn must have role 'assistant' (got '{roles[-1]}').")

    if "user" not in roles:
        errors.append(f"Line {line_num}: Must include at least one 'user' turn.")

    if total_chars > WARN_CHAR_LENGTH:
        print(
            f"[WARN] Line {line_num} is {total_chars} chars (~{total_chars // 4} tokens). "
            f"Consider splitting if longer than --max-seq-length.",
            file=sys.stderr,
        )

    return errors


def main() -> None:
    if not RAW_FILE.exists():
        sys.exit(f"Error: {RAW_FILE} not found.")

    valid_records = []
    all_errors = []
    system_prompts = set()

    with RAW_FILE.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as e:
                all_errors.append(f"Line {line_num}: Invalid JSON ({e}).")
                continue

            errs = validate_record(obj, line_num)
            if errs:
                all_errors.extend(errs)
            else:
                if obj["messages"][0]["role"] == "system":
                    system_prompts.add(obj["messages"][0]["content"])
                valid_records.append(obj)

    if all_errors:
        print("Validation FAILED with the following errors:", file=sys.stderr)
        for err in all_errors:
            print("  -", err, file=sys.stderr)
        sys.exit(1)

    if len(system_prompts) > 1:
        print(
            f"[WARN] Found {len(system_prompts)} different system prompts. "
            "Using one consistent system prompt produces a stronger tutor persona."
        )

    n = len(valid_records)
    if n < 3:
        sys.exit(f"Error: Need at least 3 valid records to split into train/valid/test (found {n}).")

    rng = random.Random(SEED)
    rng.shuffle(valid_records)

    n_valid = max(1, int(round(n * 0.10)))
    n_test = max(1, int(round(n * 0.10)))
    n_train = n - n_valid - n_test

    splits = {
        "train.jsonl": valid_records[:n_train],
        "valid.jsonl": valid_records[n_train : n_train + n_valid],
        "test.jsonl": valid_records[n_train + n_valid :],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, rows in splits.items():
        path = OUT_DIR / filename
        with path.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows):>4} records -> {path}")

    print(f"\nSuccess! Validated and split {n} total examples.")


if __name__ == "__main__":
    main()
