"""
replay.py - runs a preference reader through an evaluation timeline using the
reference SettingsStore, and returns what the store would send to the assistant
at every turn.

The reader is any function  read(message, task) -> list of preferences, where each
preference is a dict with concept, value, scope and duration. With the gold labels
as the reader, the output reproduces the timeline's gold answers exactly
(tests/test_reader_data.py checks this), so any difference with a trained reader
is the reader's fault, not the store's.
"""
from cobalt.schema import CONCEPTS, UNSPEC, load_settings_store_class

SettingsStore = load_settings_store_class()


def replay(timeline, read):
    """Returns one dict per turn: task, message, the preferences read, and the
    store's active settings and must-not-apply settings."""
    store = SettingsStore()
    out = []
    for turn in timeline["turns"]:
        task = turn["task"]
        prefs = read(turn["user_message"], task)
        one_off = None
        for p in prefs:
            if p["concept"] not in CONCEPTS:
                continue   # "other" preferences are not stored or scored
            # Lasting preferences are filed under (concept, scope) and replace any earlier
            # value there; one-offs are held for this turn only and never stored.
            if p["duration"] == "lasting":
                store.apply_lasting(p["concept"], p["scope"], p["value"])
            else:
                one_off = {**(one_off or {}), p["concept"]: p["value"]}
        # The most specific setting wins: this turn's one-off, then this task's, then "all"
        active = store.active(task, one_off)
        out.append({
            "turn": turn["turn"],
            "task": task,
            "user_message": turn["user_message"],
            "read": prefs,
            "active": active,
            "inactive": store.inactive(task, active),
            "store": {f"{c}@{s}": v for (c, s), v in sorted(store.lasting.items())},
        })
        # Spent one-offs are remembered as expired, so later turns can check they no longer
        # apply; this mirrors 07_build_timelines.py, which produced the gold answers
        if one_off:
            for c, v in one_off.items():
                if v != UNSPEC:
                    store.expired.append([c, task, v, False])
    return out

