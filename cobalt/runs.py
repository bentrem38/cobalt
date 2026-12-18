"""
runs.py - helpers shared by the evaluation scripts: finding trained reader
checkpoints, and formatting a score over several runs as mean ± standard deviation.
"""
import statistics

from cobalt.schema import REPO

CKPT_ROOT = REPO / "checkpoints" / "reader"


def list_checkpoints():
    """Names of every saved reader checkpoint in checkpoints/reader/."""
    if not CKPT_ROOT.exists():
        return []
    return sorted(p.name for p in CKPT_ROOT.iterdir() if (p / "reader_config.json").exists())


def mean_sd(values):
    """'0.812 ± 0.014' over runs, the value alone for one run, '-' for none."""
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"
