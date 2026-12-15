"""
checkers.py - scores whether an assistant's RESPONSE follows a setting.

It is used in the evaluation, not to build the dataset. From other code:
    from checkers import check, judge_prompt, parse_judge

check(concept, value, response) returns
    True   the response shows this setting
    False  it does not
    None   code cannot tell; ask the LLM judge (formality, edit_mode)

Rule-based checks (no model needed):
    length=short      at most SHORT_MAX words
    length=detailed   at least DETAILED_MIN words
    format=bullets    at least 3 bullet or numbered lines
    format=prose      no bullet or numbered lines
    emoji=use         at least one emoji
    emoji=avoid       no emojis
The thresholds are starting values. They are meant to be tuned once, on about
20 no-memory responses per task, and then fixed before the comparison runs,
so the tuning cannot favour one condition.

Self-test:   python3 scripts/checkers.py
"""
import json
import re

SHORT_MAX = 120
DETAILED_MIN = 250
BULLET_RE = re.compile(r"^\s*([-*•]|\d+[.)])\s+", re.M)
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U0001F900-\U0001F9FF]")


def word_count(text):
    return len(re.findall(r"\b[\w'-]+\b", text))


def bullet_lines(text):
    return len(BULLET_RE.findall(text))


def check(concept, value, response):
    if concept == "length":
        n = word_count(response)
        return n <= SHORT_MAX if value == "short" else n >= DETAILED_MIN
    if concept == "format":
        b = bullet_lines(response)
        return b >= 3 if value == "bullets" else b == 0
    if concept == "emoji":
        has = EMOJI_RE.search(response) is not None
        return has if value == "use" else not has
    return None  # formality and edit_mode need the judge


JUDGE_TEMPLATE = """You are grading an AI assistant's response. Answer with JSON only.

The user's message:
<<<{message}>>>

The assistant's response:
<<<{response}>>>

Questions:
1. "formality": Is the response's tone "formal", "casual", or "neutral"?
2. "edit_mode": If the user supplied their own text to improve, did the assistant
   "rewrite" it (return a full new version) or give "feedback_only" (comments or
   suggestions without a full new version)? If no text was supplied, answer "n/a".

Answer exactly like: {{"formality": "...", "edit_mode": "..."}}"""


def judge_prompt(message, response):
    return JUDGE_TEMPLATE.format(message=message, response=response)


def parse_judge(text):
    """Returns a dict like {'formality': 'formal', 'edit_mode': 'n/a'} or None."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return {k: str(out.get(k, "")).strip().lower() for k in ("formality", "edit_mode")}


def check_with_judge(concept, value, judged):
    """Uses a parsed judge answer for the two concepts code cannot check."""
    if judged is None:
        return None
    if concept == "formality":
        return judged["formality"] == value
    if concept == "edit_mode":
        return judged["edit_mode"] == value
    return None


if __name__ == "__main__":
    short = "Sure! Meeting moved to Thursday at 2 pm. Thanks."
    long_text = " ".join(["word"] * 300)
    bullets = "Here you go:\n- one\n- two\n- three"
    assert check("length", "short", short) and not check("length", "detailed", short)
    assert check("length", "detailed", long_text)
    assert check("format", "bullets", bullets) and not check("format", "prose", bullets)
    assert check("format", "prose", short)
    assert check("emoji", "use", "Great job \U0001F389") and check("emoji", "avoid", short)
    assert check("formality", "formal", short) is None
    assert parse_judge('```json\n{"formality": "Formal", "edit_mode": "n/a"}\n```') == \
        {"formality": "formal", "edit_mode": "n/a"}
    print("checkers.py self-test passed")
