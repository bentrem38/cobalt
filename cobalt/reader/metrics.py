"""
metrics.py - scores the reader's predictions against the gold labels.

Preference scores answer "does the reader extract preferences correctly?" at four
levels of strictness, each one adding a field:
    concept           e.g. it found a length preference
    + value           ... that asks for short responses
    + scope           ... for emails
    + duration        ... from now on            (= the whole preference is right)
Each level reports micro precision, recall and F1 over preferences.

Other scores:
    exact_match       share of messages whose whole preference list is right
    negative_fp_rate  share of messages with no preference where the reader found one
    evidence_f1       overlap between predicted and gold evidence words, by character,
                      per evidence type and overall ("does it rely on the right words?")
Standard library only.
"""
from collections import defaultdict

from cobalt.reader.data import EVIDENCE_TYPES, OTHER, PRESENT

LEVELS = {
    "concept": lambda p: (p["concept"],),
    "value": lambda p: (p["concept"], p["value"]),
    "scope": lambda p: (p["concept"], p["value"], p["scope"]),
    "full": lambda p: (p["concept"], p["value"], p["scope"], p["duration"]),
}


def _norm(p):
    """Copy of a preference with an "other" value replaced by "present": the reader
    only predicts that an "other" request exists, not its wording.
    """
    return {**p, "value": PRESENT if p["concept"] == OTHER else p["value"]}


def _prf(tp, fp, fn):
    """Precision, recall and F1 from true positive, false positive and false negative counts."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def preference_scores(gold_lists, pred_lists):
    """Micro-averaged P/R/F1 at each strictness level. Each message's preferences are
    compared as sets of keys (e.g. (concept, value) at the "value" level); counts are
    summed over all messages before computing the ratios.
    """
    out = {}
    for name, key in LEVELS.items():
        tp = fp = fn = 0
        for gold, pred in zip(gold_lists, pred_lists):
            g = {key(_norm(p)) for p in gold}
            q = {key(_norm(p)) for p in pred}
            tp += len(g & q)
            fp += len(q - g)
            fn += len(g - q)
        out[name] = _prf(tp, fp, fn)
    return out


def per_concept_f1(gold_lists, pred_lists):
    """Whole-preference F1 for each concept separately."""
    counts = defaultdict(lambda: [0, 0, 0])
    key = LEVELS["full"]
    for gold, pred in zip(gold_lists, pred_lists):
        g = {key(_norm(p)) for p in gold}
        q = {key(_norm(p)) for p in pred}
        for t in g & q:
            counts[t[0]][0] += 1
        for t in q - g:
            counts[t[0]][1] += 1
        for t in g - q:
            counts[t[0]][2] += 1
    return {c: _prf(*v)["f1"] for c, v in sorted(counts.items())}


def exact_match(gold_lists, pred_lists):
    """Share of messages whose full preference set is exactly right (including empty)."""
    key = LEVELS["full"]
    hits = sum({key(_norm(p)) for p in g} == {key(_norm(p)) for p in q}
               for g, q in zip(gold_lists, pred_lists))
    return round(hits / max(len(gold_lists), 1), 4)


def negative_fp_rate(gold_lists, pred_lists):
    """Among messages with no preference, the share where the reader found one."""
    neg = [(g, q) for g, q in zip(gold_lists, pred_lists) if not g]
    return round(sum(bool(q) for _, q in neg) / max(len(neg), 1), 4)


def _chars(text, spans):
    """(position, type) pairs covered by the spans, ignoring whitespace and edge punctuation."""
    out = set()
    for a, b, kind in spans:
        for i in range(a, min(b, len(text))):
            if not text[i].isspace() and text[i] not in ",.;:!?\"'“”":
                out.add((i, kind))
    return out


def evidence_scores(texts, gold_spans, pred_spans):
    """Character-level F1 between predicted and gold evidence, per evidence type and
    overall. Counting characters (not whole spans) gives partial credit for spans
    that are nearly right.
    """
    per = {k: [0, 0, 0] for k in EVIDENCE_TYPES}
    for text, g, q in zip(texts, gold_spans, pred_spans):
        gc, qc = _chars(text, g), _chars(text, q)
        for k in EVIDENCE_TYPES:
            gk = {c for c in gc if c[1] == k}
            qk = {c for c in qc if c[1] == k}
            per[k][0] += len(gk & qk)
            per[k][1] += len(qk - gk)
            per[k][2] += len(gk - qk)
    total = [sum(v[i] for v in per.values()) for i in range(3)]
    return {"overall": _prf(*total)["f1"], **{k: _prf(*v)["f1"] for k, v in per.items()}}


def all_scores(examples, gold_lists, pred_lists, pred_spans):
    """Everything at once, plus exact match split by data source."""
    by_source = defaultdict(lambda: ([], []))
    for e, g, q in zip(examples, gold_lists, pred_lists):
        by_source[e.get("source", "")][0].append(g)
        by_source[e.get("source", "")][1].append(q)
    return {
        "n_messages": len(examples),
        "preferences": preference_scores(gold_lists, pred_lists),
        "exact_match": exact_match(gold_lists, pred_lists),
        "exact_match_by_source": {s: exact_match(g, q) for s, (g, q) in sorted(by_source.items())},
        "negative_fp_rate": negative_fp_rate(gold_lists, pred_lists),
        "per_concept_f1": per_concept_f1(gold_lists, pred_lists),
        "evidence_f1": evidence_scores([e["text"] for e in examples],
                                       [e["evidence"] for e in examples], pred_spans),
    }
