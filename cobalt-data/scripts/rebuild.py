"""
rebuild.py - rebuilds the whole dataset from its inputs with one command.

    python3 scripts/rebuild.py

Runs, in order, and stops at the first failure:
  01_generate.py                 templates -> data/raw/
  02_paraphrase.py import        only if data/interim/paraphrase_replies/ holds replies
  03_import_human.py             only if annotation/human_written.csv exists
  04_build_dataset.py            merge, dedupe, split -> data/final/
  05_validate.py                 fails the rebuild if there is any error
  07_build_timelines.py          evaluation timelines -> data/final/

The inputs live in git (templates, paraphrase replies, the flagged-paraphrase sheet,
the human-written sheet); everything this script writes is generated and is NOT
committed. The same inputs always give the same dataset on any machine, including the
GitHub check, so a git tag such as v1.0 pins an exact dataset.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(label, args):
    print(f"\n=== {label} ===", flush=True)
    result = subprocess.run([sys.executable, *args], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\nStopped: '{label}' failed (exit code {result.returncode}). Fix the problem above and rerun.")


def main():
    replies = ROOT / "data" / "interim" / "paraphrase_replies"
    human = ROOT / "annotation" / "human_written.csv"

    run("1. Generate template messages", ["scripts/01_generate.py"])
    if replies.exists() and (any(replies.glob("*.txt")) or any(replies.glob("*.json"))):
        run("2. Import paraphrases", ["scripts/02_paraphrase.py", "import"])
    else:
        print("\n=== 2. Import paraphrases === skipped (no replies yet)")
        stale = ROOT / "data" / "interim" / "paraphrases.jsonl"
        if stale.exists():
            stale.unlink()   # never build from an old import whose replies are gone
    if human.exists():
        run("3. Import human-written messages", ["scripts/03_import_human.py"])
    else:
        print("\n=== 3. Import human-written messages === skipped (no annotation/human_written.csv yet)")
        stale = ROOT / "data" / "interim" / "human.jsonl"
        if stale.exists():
            stale.unlink()   # never build from an old import whose sheet is gone
    run("4. Build the dataset", ["scripts/04_build_dataset.py"])
    run("5. Validate", ["scripts/05_validate.py"])
    run("7. Build evaluation timelines", ["scripts/07_build_timelines.py"])
    print("\nRebuild finished with no errors. The dataset is in data/final/.")


if __name__ == "__main__":
    main()
