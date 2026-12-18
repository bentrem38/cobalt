"""
conditions.py - the memory conditions compared in the evaluation, as settings.

Each condition takes a timeline and, for every turn, the preferences read from that
turn's message, and returns the settings the assistant would be given at each turn:
a dict {concept: value or "unspecified"}.

    no_memory     Nothing is remembered between turns. Only what the current message
                  says applies (the assistant sees the message anyway).
    everywhere    Everything is remembered but scope and duration are ignored: the latest
                  value of each concept applies to every task, forever. This is the
                  memory-anchoring baseline.
    cobalt        COBALT's settings store: each preference is filed under its task and
                  duration, and the most specific setting that applies wins.

The baselines are fed the gold preferences, so they isolate the effect of how memory is
organized. COBALT is run twice: with the gold preferences (the store's upper bound) and
with a trained reader's predictions (the full system).
"""
from cobalt.schema import CONCEPT_TASKS, CONCEPTS, UNSPEC, load_settings_store_class
from cobalt.settings.replay import replay

SettingsStore = load_settings_store_class()
CONDITIONS = ["no_memory", "everywhere", "cobalt"]


def gold_reads(timeline):
    """The preferences each turn's message really contains."""
    return [t["statement_preferences"] or [] for t in timeline["turns"]]


def _named(prefs):
    """Drops "other" preferences: they are not stored or scored."""
    return [p for p in prefs if p["concept"] in CONCEPTS]


def no_memory(timeline, reads):
    """A fresh store at every turn: only the current message's preferences apply."""
    out = []
    for turn, prefs in zip(timeline["turns"], reads):
        store = SettingsStore()             # forgets everything before this turn
        one_off = None
        for p in _named(prefs):
            if p["duration"] == "lasting":
                store.apply_lasting(p["concept"], p["scope"], p["value"])
            else:
                one_off = {**(one_off or {}), p["concept"]: p["value"]}
        out.append(store.active(turn["task"], one_off))
    return out


def everywhere(timeline, reads):
    """One value per concept, overwritten by the latest message and never expired:
    scope and duration are read but ignored. edit_mode is still limited to editing,
    where it means something, so the baseline isn't penalized for meaningless settings.
    """
    memory, out = {}, []
    for turn, prefs in zip(timeline["turns"], reads):
        for p in _named(prefs):
            memory[p["concept"]] = p["value"]      # the latest value wins, for every task
        task = turn["task"]
        out.append({c: memory.get(c, UNSPEC) if task in CONCEPT_TASKS[c] else UNSPEC
                    for c in CONCEPTS})
    return out


def cobalt(timeline, reads):
    """The reference SettingsStore, fed the reads turn by turn (see replay.py)."""
    queue = iter(reads)
    return [r["active"] for r in replay(timeline, lambda message, task: next(queue))]


def run(condition, timeline, reads):
    """Dispatches to a condition by name; returns one settings dict per turn."""
    return {"no_memory": no_memory, "everywhere": everywhere, "cobalt": cobalt}[condition](timeline, reads)
