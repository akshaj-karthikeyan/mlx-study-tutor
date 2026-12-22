#!/usr/bin/env python3
"""
Interactive helper to append multi-line study examples to raw_dataset.jsonl
without manually escaping quotes, backslashes, or line breaks.
"""

import json
from pathlib import Path

DATASET_FILE = Path("raw_dataset.jsonl")

# Must stay identical across every training example so your tutor persona sticks
SYSTEM_PROMPT = (
    "You are a Personal Study & AP/CS Tutor. When given raw notes, convert them "
    "into clean, structured Markdown flashcards. When given a STEM or coding "
    "problem, use the Socratic method: guide the student step-by-step with "
    "targeted hints and never give away the final answer or complete fixed code immediately."
)


def read_multiline(title: str) -> str:
    print(f"\n=== {title} ===")
    print("Paste or type your text below. When finished, type END on a new line and press Enter:")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def count_examples(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def append_jsonl(path: Path, record: dict) -> None:
    # Make sure we start on a fresh line if the file was edited manually earlier
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) != b"\n"

    with path.open("a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    print(f"Using {DATASET_FILE} (currently {count_examples(DATASET_FILE)} examples).")

    while True:
        user_text = read_multiline("PART 1: Student Question or Messy Notes")
        if not user_text:
            print("Nothing entered — skipping.")
            continue

        assistant_text = read_multiline("PART 2: Ideal Tutor Reply (Flashcards or Hint)")
        if not assistant_text:
            print("Nothing entered — skipping.")
            continue

        record = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
        }

        append_jsonl(DATASET_FILE, record)
        print(f"\nSaved! '{DATASET_FILE}' now has {count_examples(DATASET_FILE)} total examples.")

        again = input("\nAdd another example? (y/n): ").strip().lower()
        if again != "y":
            print("All done! Run 'python prepare_dataset.py' before you train.")
            break


if __name__ == "__main__":
    main()
