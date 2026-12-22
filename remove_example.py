#!/usr/bin/env python3
"""
Lists all examples in raw_dataset.jsonl with a readable preview
and lets you safely delete one by number.
"""

import json
from pathlib import Path

DATASET_FILE = Path("raw_dataset.jsonl")


def get_preview(raw_line: str) -> str:
    try:
        obj = json.loads(raw_line)
        for msg in obj.get("messages", []):
            if msg.get("role") == "user":
                text = msg["content"].replace("\n", " ")
                return text[:80] + ("..." if len(text) > 80 else "")
        return "(no user message found)"
    except json.JSONDecodeError:
        return "[BROKEN JSON] " + raw_line.strip()[:65]


def main() -> None:
    if not DATASET_FILE.exists():
        print("raw_dataset.jsonl not found.")
        return

    lines = [line for line in DATASET_FILE.read_text(encoding="utf-8").splitlines(keepends=True) if line.strip()]
    if not lines:
        print("raw_dataset.jsonl is empty.")
        return

    print(f"\nFound {len(lines)} examples in {DATASET_FILE}:\n")
    for idx, line in enumerate(lines, start=1):
        print(f"  [{idx}] {get_preview(line)}")

    choice = input("\nEnter the number to delete (or 'q' to cancel): ").strip().lower()
    if choice == "q" or not choice:
        print("Cancelled — nothing was changed.")
        return

    if not choice.isdigit() or not (1 <= int(choice) <= len(lines)):
        print("Invalid number — nothing was changed.")
        return

    remove_idx = int(choice) - 1
    removed_preview = get_preview(lines[remove_idx])
    confirm = input(f"Delete [{choice}] \"{removed_preview}\"? (y/n): ").strip().lower()
    if confirm != "y":
        print("Cancelled — nothing was changed.")
        return

    del lines[remove_idx]
    DATASET_FILE.write_text("".join(lines), encoding="utf-8")
    print(f"\nDeleted example #{choice}. {len(lines)} examples left.")
    print("Reminder: run 'python3 prepare_dataset.py' to update your data/ folder.")


if __name__ == "__main__":
    main()
