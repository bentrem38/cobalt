"""03_import_human.py - converts human-written messages into dataset records.

The human-written messages form a separate split, test_human, used only for
evaluation. They measure performance on natural wording that no template
produced.

Input format
------------
annotation/human_written.csv follows annotation/human_written_template.csv. It
has ONE ROW PER PREFERENCE: a row with an empty text cell continues the message
above it, so a message with two preferences takes two rows, and a message with
no preference is a single row with empty label cells. Rows whose author is
EXAMPLE are skipped.

Each preference row holds the label AND the words that justify it:
  concept, value        the preference; concept 'other' for anything outside the
                        five concepts, with a short description as the value
  value_words           the words that express it      e.g. "keep it super short"
  scope, scope_words    the task, and the words that name it
                        (empty words mean the current task)
  duration, duration_words   one_off or lasting, and the time cue
                        (empty when the labeling rules determine it; see README.md)
  update_words          words that revise an earlier preference ("actually, I changed my mind")

Usage
-----
    python3 scripts/03_import_human.py
Reads:   annotation/human_written.csv
Writes:  data/interim/human.jsonl
Problems are reported with their spreadsheet row numbers.
"""
import sys
from collections import Counter

from common import (ANNOT, INTERIM, TASKS, check_record, group_sheet_rows, make_id,
                    parse_sheet_prefs, read_csv, write_jsonl)

SRC = ANNOT / "human_written.csv"


def main():
    if not SRC.exists():
        sys.exit(f"Missing {SRC}. Save the human-written sheet as CSV at that path.")
    good, n_problems = [], 0
    for n, head, rows in group_sheet_rows(read_csv(SRC)):
        author = head.get("author", "").strip()
        if author.upper() == "EXAMPLE":
            continue
        problems = []
        if not head.get("text"):
            problems.append("this row continues a message, but there is no message above it")
        task = head.get("task_context", "").strip().lower()
        if task not in TASKS:
            problems.append(f"task_context: '{head.get('task_context')}' is not one of {TASKS}")
        if problems:
            n_problems += 1
            print(f"Row {n}: " + "; ".join(problems))
            continue
        prefs, problems = parse_sheet_prefs(rows, head["text"], task)
        rec = {
            "id": make_id("h", head["text"], task),
            "text": head["text"],
            "task_context": task,
            "preferences": prefs,
            "has_preference": bool(prefs),
            "source": "human",
            "template_family": f"human:{author or 'unknown'}",
            "split": "test_human",
            "kind": "human",
            "author": author,
            "notes": " ".join(r.get("notes", "") for r in rows).strip(),
        }
        problems += check_record(rec)
        if problems:
            n_problems += 1
            last = n + len(rows) - 1
            where = f"Row {n}" if last == n else f"Rows {n}-{last}"
            print(f"{where} ({head['text'][:50]!r}):")
            for p in problems:
                print(f"    - {p}")
            continue
        good.append(rec)

    write_jsonl(INTERIM / "human.jsonl", good)
    print(f"\nImported {len(good)} human-written messages -> data/interim/human.jsonl")
    print(f"Messages with problems (not imported): {n_problems}")
    print("By author:", dict(Counter(r["author"] for r in good)))
    print("Preferences:", sum(len(r["preferences"]) for r in good),
          "| messages without a preference:", sum(not r["has_preference"] for r in good))


if __name__ == "__main__":
    main()
