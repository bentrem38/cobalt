"""
schema.py - loads the dataset's label schema from cobalt-data/scripts/common.py.

The dataset scripts are the single source of truth for the schema (concepts,
values, tasks, scopes, durations). This module imports them from there instead of
copying them, so the model code can never drift from the labels.

It also loads the reference SettingsStore from cobalt-data/scripts/07_build_timelines.py,
which computes the timelines' gold answers.
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "cobalt-data"
SCRIPTS = DATA_DIR / "scripts"
FINAL = DATA_DIR / "data" / "final"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import common  # noqa: E402  (cobalt-data/scripts/common.py)

TASKS = common.TASKS                  # tutoring, email, editing
SCOPES = common.SCOPES                # the tasks plus "all"
DURATIONS = common.DURATIONS          # one_off, lasting
CONCEPTS = common.CONCEPTS            # named concept -> its two values
OTHER = common.OTHER                  # "other"
ALL_CONCEPTS = common.ALL_CONCEPTS
CONCEPT_TASKS = common.CONCEPT_TASKS  # tasks each concept can apply to
UNSPEC = common.UNSPEC                # "unspecified"


def load_settings_store_class():
    """Returns the reference SettingsStore class from 07_build_timelines.py."""
    path = SCRIPTS / "07_build_timelines.py"
    spec = importlib.util.spec_from_file_location("build_timelines", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SettingsStore
