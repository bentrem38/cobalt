"""00_check_setup.py - checks that this computer can run the pipeline.

It confirms that Python is version 3.9 or newer and that the folders the other
scripts read from and write to are in place. Nothing is installed or changed.

Usage, from the cobalt-data folder:
    python3 scripts/00_check_setup.py
"""
import sys
from pathlib import Path

ok = True
if sys.version_info < (3, 9):
    print(f"Python {sys.version.split()[0]} is too old: install Python 3.9 or newer.")
    ok = False
else:
    print(f"Python {sys.version.split()[0]}: OK")

root = Path(__file__).resolve().parent.parent
for name in ["templates/preference_phrases.csv", "templates/scope_phrases.csv",
             "templates/duration_cues.csv", "templates/requests.csv", "templates/negatives.csv"]:
    if (root / name).exists():
        print(f"{name}: OK")
    else:
        print(f"{name}: MISSING")
        ok = False
for d in ["data/raw", "data/interim", "data/final", "annotation"]:
    (root / d).mkdir(parents=True, exist_ok=True)

import os
print("COBALT_API_KEY:", "set" if os.environ.get("COBALT_API_KEY") else
      "not set (only needed for: 02_paraphrase.py api)")
print("\nAll good. Next: python scripts/01_generate.py" if ok else "\nFix the problems above first.")
