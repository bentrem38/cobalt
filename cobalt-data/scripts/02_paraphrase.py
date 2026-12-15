"""02_paraphrase.py - has a language model produce natural versions of template messages.

Purpose
-------
Template messages have exact labels but repetitive wording. A language model
produces a natural message with the same labels, so that a model trained on the
data learns the language rather than the templates.

Method
------
Two modes, chosen when the batches are made:
  write     (default) The model never sees the template sentence. It writes a new
            message from the labels ("meaning"), a topic for the request it
            makes up (from lists of 70 subjects, 63 email situations and 45
            kinds of writing), the chat situation, a writing style and a
            persona. Hand-written hard negatives are passed as written. Situations: opening
            (first message of a chat), follow_up (partway through, may refer back),
            reaction (right after the assistant's answer) and aside (mentioned in
            passing). Replies to write-mode batches end in _write.
  rewrite   The model rewords the template message, request included.
In write mode the labels are given as short codes, and each message gets a suggested
time phrase and revision phrase from rotating lists, so that a few stock phrases do
not dominate; the import step prints the most common phrases so this can be checked.
In both modes the model never assigns labels: they are copied from the template
message. It also returns the words in its text that carry each preference's
value, scope and duration (the evidence), which the import step verifies.
Each item is assigned one of eight writing styles (terse, casual, neutral,
formal, background, wordy, second_language, direct), chosen from its id, so the
messages vary in register and length; accepted messages record their style.

Commands
--------
  batches   Selects a share of the template messages (default 0.75) and writes
            them in batches (default 30 per batch), each with a ready-to-paste
            prompt; --mode write (default) or --mode rewrite. Prints a token
            estimate for the selected batches.
              -> data/interim/paraphrase_batches/batch_###.json
              -> data/interim/paraphrase_batches/batch_###_prompt.txt

  api       Sends the batches to a model and saves one reply file per batch.
            Batches that already have a reply are skipped, so an interrupted run
            resumes. --limit N sends at most N batches. Token use is logged per
            batch and summarized at the end.
              -> data/interim/paraphrase_replies/
              -> data/interim/paraphrase_usage.csv
            Providers:
              (default)                                      Anthropic API, claude-haiku-5-5
              --model <name>                                 another Anthropic model
              --provider openai --model <name>               an OpenAI-compatible API
              --provider openai --base-url <url> --model <name>
                                                             a self-hosted OpenAI-compatible
                                                             server (e.g. vLLM, Ollama)
            The API key is read from the environment variable COBALT_API_KEY.
            Anthropic requests ask for low thinking effort (--effort) and allow
            32,000 output tokens, thinking included (--max-tokens). A reply cut
            off at that limit is reported and not saved.
            Replies can also be produced manually: paste a batch's prompt file
            into a chat interface and save the answer in
            data/interim/paraphrase_replies/ as a .txt or .json file, with a
            name ending in _write (e.g. batch_001_ab_write.txt) for write mode.

  import    Checks every reply against its original message and keeps the
            rewrites that pass. Can be rerun at any time.
              -> data/interim/paraphrases.jsonl        accepted rewrites
              -> data/interim/paraphrase_flagged.csv   rejected or flagged rewrites
            Hard problems reject a rewrite (can_rescue = no): evidence missing
            from the rewrite, an altered quotation, or a broken labeling rule.
            Soft problems flag it (can_rescue = yes): the request lost most of
            its content, scope or time words were dropped or added, or the words
            saying a preference replaces an earlier one are missing. For written
            messages these heuristics use stricter word lists and ignore length,
            since a written message shares no wording with its template. A flagged
            rewrite whose 'keep' column is set to yes is accepted on the next
            import, and the decision persists across rebuilds.

Usage
-----
    python3 scripts/02_paraphrase.py batches
    python3 scripts/02_paraphrase.py api --limit 1
    python3 scripts/02_paraphrase.py api
    python3 scripts/02_paraphrase.py import
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from common import (INTERIM, OTHER, PREF_FIELDS, RAW, SEED, check_record, clean_words,
                    describe, exact_words, find_words, infer_bases, make_id, norm,
                    read_csv, read_jsonl, tokens, write_csv, write_jsonl)
import hashlib

BATCH_DIR = INTERIM / "paraphrase_batches"
REPLY_DIR = INTERIM / "paraphrase_replies"
ACCEPTED = INTERIM / "paraphrases.jsonl"
FLAGGED = INTERIM / "paraphrase_flagged.csv"

PROMPT_HEADER = """You are helping build a dataset of messages that people send to an AI assistant: students,
professionals and anyone else asking for an explanation, help with an email, or help editing their writing.
Each item below has a "message", a "meaning" and a "style". Rewrite each message so it reads as if a
different real person wrote it, in the item's style.

Styles:
- terse: one quick line with only the essential words, as if typed in a hurry; keep the request's key words.
- casual: relaxed texting; lowercase, abbreviations such as u, pls and thx, loose punctuation.
- neutral: plain and polite, ordinary full sentences, no slang.
- formal: careful grammar and courteous wording, as if writing to a professional.
- background: add one or two sentences about the person's situation (why they need this, a deadline,
  what they already tried).
- wordy: a long, conversational message with an aside or a hedge; a run-on sentence is fine.
- second_language: written by someone whose first language is not English; slightly unusual word order or
  a small grammar slip, but the meaning is clear.
- direct: businesslike imperatives, no greeting and no thanks.

Rules:
1. Keep the meaning exactly: the same preference(s), the same tasks each one covers, and the same duration
   (this message only versus from now on). The "meaning" field lists each preference with a number.
2. Rewrite the WHOLE message, including any task request in it, and keep what the request asks for. Do not
   add a new preference. Anything you add, such as background, must not say how answers should look, how
   long they should be, which tasks they apply to, or how long a preference lasts.
3. Follow the item's style, and change the sentence structure, not just the words: put the preference
   before, inside or after the request; split it across sentences; or phrase it as a polite hedge ("maybe
   keep it shorter?") when the meaning stays the same. Typos only where the style allows them.
4. Where the meaning says "keep words that say which task(s)", name those tasks in your words. Where it says
   "keep words that say how long", keep a phrase that shows it ("from now on", "this time", "for now").
   Where it says "no task or time words", do not add any.
5. Keep anything inside quotation marks exactly as it is, character for character.
6. Answer with a JSON list only: one object per item, with the keys "id" (copied exactly), "text" (your
   rewrite) and "evidence". "evidence" has one entry per numbered preference, in the same order. Each entry
   has "value", "scope" and "duration": the EXACT words, copied from your rewrite, that say what the
   preference is, which task(s) it covers and how long it lasts. Use "" for "scope" or "duration" when your
   rewrite has no such words. If your rewrite says the user is changing an earlier preference ("actually,
   I changed my mind"), copy those words into "update". For a message with no preference, "evidence" is [].

Example answer for two items, the first in the formal style and the second in the background style:
[{"id": "t_123", "text": "Could you explain how vaccines train the immune system? Also, from here on, please keep your replies brief whenever we work on emails.", "evidence": [{"value": "keep your replies brief", "scope": "whenever we work on emails", "duration": "from here on"}]},
 {"id": "t_456", "text": "I'm applying for a research assistant job and the deadline is Friday. Just this once, could you point out the problems in my cover letter without rewriting it?", "evidence": [{"value": "point out the problems in my cover letter without rewriting it", "scope": "", "duration": "Just this once"}]}]

Items:
"""

WRITE_HEADER = """You are helping build a dataset of messages that people send to an AI assistant in the middle of
real chats: students, professionals and anyone else asking for an explanation, help with an email, or help
editing their writing. You write each message from scratch, as that person would type it.

Each item has these fields:
- "meaning": the preference(s) the message must express, numbered. Each one gives what the person wants
  (for example "length: short" or "tone: casual"), what it applies to, and either a suggested time phrase
  or "no time phrase". "no preference" means the message only asks for its task.
- "context": what the person is working on in this chat: tutoring, email or editing.
- "topic": what the message should also ask for, described briefly. Write the actual request in the
  person's own words, with concrete details you make up. When the topic is something to edit, include a short
  draft (one to three sentences, in quotation marks) for the assistant to work on.
- "task": a request already written out, which the message must contain. Keep its subject, and copy anything
  inside quotation marks exactly.
- An item with neither "topic" nor "task" states its preference(s) and asks for nothing else; a short remark
  about what the person is doing is fine.
- "persona": who is writing. Let it shape the details and the background, never the preferences.
- "situation": where the message falls in the chat.
- "style": how the person writes.

Situations:
- opening: the first message of a new chat.
- follow_up: partway through a chat; it can refer back to something earlier in the conversation.
- reaction: sent right after the assistant's last answer; the preference comes as a reaction to that answer.
- aside: the preference is mentioned in passing, before or after asking for something else.

Styles:
- terse: one quick line with only the essential words, as if typed in a hurry.
- casual: relaxed texting; lowercase, abbreviations such as u, pls and thx, loose punctuation.
- neutral: plain and polite, ordinary full sentences, no slang.
- formal: careful grammar and courteous wording, as if writing to a professional.
- background: one or two sentences about the person's situation (why they need this, a deadline, what they
  already tried).
- wordy: a long, conversational message with an aside or a hedge; a run-on sentence is fine.
- second_language: written by someone whose first language is not English; slightly unusual word order or
  a small grammar slip, but the meaning is clear.
- direct: businesslike imperatives, no greeting and no thanks.

Rules:
1. Express exactly the preferences in "meaning", with the same tasks and the same duration, and nothing
   else about how answers should look: no other wish about length, format, tone, emojis or editing, not even
   in a reaction, the request you write, a draft or the background.
2. Say each preference the way this person would, in your own words. The labels in "meaning" are codes, not
   wording to copy. Avoid these overused phrasings: "long and detailed", "formal, professional tone",
   "casual, relaxed tone", "rewrite my text", "paragraphs rather than bullet points", "from now on" and
   "just this once" (unless they are the suggested time phrase), and "I changed my mind" (unless it is the
   suggested phrase).
3. Where a time phrase is suggested, use it or a close variant, placed wherever it fits naturally. Where the
   meaning says "no time phrase", include none: the duration then follows from what the preference applies to.
4. Where the meaning says to name the task(s), name them in your own words, and vary how you do it. Where it
   says "point at this one item", refer to the one thing at hand (this draft, this question). Where it says
   "no words naming a task", include none.
5. Where the meaning says the preference replaces an earlier one, say so with the suggested phrase or a close
   variant.
6. Copy anything inside quotation marks in "task" exactly as it is, character for character.
   Do not reuse the persona's wording as an opening ("As a nurse, ..."); let it show through the details.
7. Vary how messages begin. Most should not start with thanks, "ok" or a greeting.
8. Answer with a JSON list only: one object per item, with the keys "id" (copied exactly), "text" (your
   message) and "evidence". "evidence" has one entry per numbered preference, in the same order. Each entry
   has "value", "scope" and "duration": the EXACT words, copied from your message, that say what the
   preference is, which task(s) or item it covers and how long it lasts. Use "" for "scope" or "duration"
   when your message has no such words. Copy the words that say a preference replaces an earlier one into
   "update". For a message with no preference, "evidence" is [].

Example answer for three items:
- t_1, follow_up and casual: "(1) format: prose, no lists | applies to: email tasks (name the task(s) in your own words) | time phrase: \"by default\" or a close variant"
- t_2, reaction and neutral: "(1) length: short | applies to: only this message (no words naming a task) | time phrase: \"on this one\" or a close variant"
- t_3, aside and background, persona "a farmer", topic "an email to a neighbor about a fallen tree branch": "(1) tone: casual | applies to: every task (name the task(s) in your own words) | no time phrase"
[{"id": "t_1", "text": "got it. btw by default when ur writing emails for me can u just do normal sentences, no lists", "evidence": [{"value": "just do normal sentences, no lists", "scope": "when ur writing emails for me", "duration": "by default"}]},
 {"id": "t_2", "text": "That was more than I needed. On this one, could you give me just the key point in two or three sentences?", "evidence": [{"value": "give me just the key point in two or three sentences", "scope": "", "duration": "On this one"}]},
 {"id": "t_3", "text": "The storm last night dropped a big branch from my oak onto the Hendersons' fence, and I'd like to let them know before they spot it. Can you help me write to them? And whatever we're working on, you can loosen up the tone with me.", "evidence": [{"value": "loosen up the tone", "scope": "whatever we're working on", "duration": ""}]}]

Items:
"""

# Where each written message falls in the chat. A reaction needs a preference to react with.
SITUATIONS = [("opening", 1.0), ("follow_up", 1.0), ("reaction", 0.8), ("aside", 1.0)]


def weighted_pick(key, options):
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    total = sum(w for _, w in options)
    acc = 0.0
    for name, weight in options:
        acc += weight / total
        if h < acc:
            return name
    return options[-1][0]


def situation_for(item_id, has_preference):
    options = SITUATIONS if has_preference else [("opening", 1.0), ("follow_up", 1.0)]
    return weighted_pick("situation:" + item_id, options)


# ---------------------------------------------------------------------------
# Automatic checks (heuristics). A paraphrase must still show every label.
# ---------------------------------------------------------------------------
NEG = r"(no|don'?t|dont|do not|without|skip|leave out|avoid|never|not|none|zero|cut|ditch|drop|lose|stop|less)"
CONCEPT_PATTERNS = {
    ("length", "short"): r"\b(short|shorter|brief|briefly|concise|quick|succinct|compact|few (sentences|lines|words)|to the point|tl;?dr|bite.?sized|tight|keep it small|not too long|boil\w* (it )?down|sum\w* (it )?up|nutshell|shorten|trim|(one|two|three|a) (sentence|line)s?|a lot to read|wall of text|too long)\b",
    ("length", "detailed"): r"\b(detail|details|detailed|depth|in.?depth|thorough|thoroughly|longer|long|complete|comprehensive|elaborate|full|fully|everything|step.?by.?step|extensive|deep|deeper|walk me through|spell (it|things) out|don'?t skip|more depth|in full)\b",
    ("format", "bullets"): r"\b(bullet|bullets|bulleted|list|lists|listed|points)\b",
    ("format", "prose"): r"\b(paragraph|paragraphs|prose|full sentences|flowing|no (bullet|bullets|lists?)|without (bullet|bullets|lists?)|avoid (bullet|bullets|lists?)|not (as )?a list|normal text|write normally|regular text|write (it )?out|skip the (bullet|bullets|bullet points|lists?)|no (bullet points|lists)|sentences)\b",
    ("formality", "formal"): r"\b(formal|formally|professional|professionally|polite|proper|business.?like|respectful)\b",
    ("formality", "casual"): r"\b(casual|casually|informal|relaxed|friendly|chill|laid.?back|stiff|conversational|friend|loose|chatty|easygoing|loosen up|drop the formal|less formal|talk normally|like a (friend|person|human))\b",
    ("emoji", "use"): r"(emoji|emojis|emoticon|smiley)",
    ("emoji", "avoid"): r"(emoji|emojis|emoticon|smiley)",
    ("edit_mode", "feedback_only"): r"\b(feedback|comment|comments|point out|notes|suggest|suggestions|critique|flag|don'?t (rewrite|change)|leave (my|the) (wording|text|writing)|without (rewriting|changing)|as is)\b",
    ("edit_mode", "rewrite"): r"\b(rewrite|re-write|rework|redo|re-do|rewritten|own words|from scratch|new version|rephrase|overhaul)\b",
}
SCOPE_PATTERNS = {
    "email": r"\b(e-?mails?|mail|messages?|repl(y|ies)|inbox)\b",
    "tutoring": r"\b(tutor\w*|explain\w*|stud(y|ying)|learn\w*|teach\w*|lessons?|concepts?|questions?|homework|class|course)\b",
    "editing": r"\b(edit\w*|drafts?|papers?|writing|paragraphs?|essays?|manuscripts?|revis\w*|proofread\w*)\b",
}
ALL_PATTERN = (r"\b(everything|every ?thing|all (our|my|of|the|your|tasks|kinds|types)|every (task|chat|conversation|time|kind|type)"
               r"|any (task|kind|type)|across the board|across (all|every)|no matter what|regardless|anything|whatever|in general|universally)\b")
LASTING_PATTERN = r"\b(from now on|going forward|from here on|from this point|in the future|starting (today|now)|always|every time|whenever|any ?time|for good|onwards?|moving forward|next time|all future|future|permanently|default|as a rule|onward)\b"
ONE_OFF_PATTERN = r"\b(just|only|this|right now|today|for now|once|at the moment|for the moment|rush|short on time|currently)\b"
STRICT_ONE_OFF = r"\b(just this once|this time|this one|for now|right now|today only|only this)\b"
# Stricter versions for written messages, which often mention questions, replies or "anything"
# in passing without naming a task or a duration.
STRICT_SCOPE_PATTERNS = {
    "email": r"\b(e-?mails?|inbox)\b",
    "tutoring": r"\b(tutor\w*|teach\w*|lessons?|homework)\b",
    "editing": r"\b(edit\w*|proofread\w*|manuscripts?|revis\w*)\b",
}
STRICT_ALL_PATTERN = r"\b(across the board|no matter what|regardless of (the )?task|for (everything|anything) (you|we))\b"
STRICT_LASTING = r"\b(from now on|going forward|from here on|from this point|starting (today|now)|for good|moving forward|all future|permanently)\b"
VERY_STRICT_ONE_OFF = r"\b(just this once|this time only|only this time|for this one only)\b"


def has(pattern, text):
    return re.search(pattern, text, flags=re.I) is not None


def negated(word_pattern, text):
    """True if a negation word appears within 5 words before the target word, or a
    word such as 'out' follows it closely ("leave the emojis out")."""
    words = norm(text).split()
    for i, w in enumerate(words):
        if re.fullmatch(word_pattern, w):
            window = " ".join(words[max(0, i - 5):i])
            after = " ".join(words[i + 1:i + 3])
            if re.search(rf"\b{NEG}\b", window) or re.search(r"\b(out|free)\b", after):
                return True
    return False


QUOTED = re.compile(r"[“\"]([^”\"]{10,})[”\"]")
STOP = {"can", "you", "your", "the", "and", "for", "with", "this", "that", "please", "could", "would",
        "what", "how", "about", "from", "into", "have", "help", "write", "make", "give", "some", "just"}


def request_problems(parent, para, written=False):
    """Hard: quoted text must survive word for word. Soft: the request must keep its content.
    In write mode a template request is replaced by a made-up one, so neither check applies."""
    hard, soft = [], []
    if written and parent.get("request_text"):
        return hard, soft
    canon = lambda t: re.sub(r"\s+", " ", t.replace("’", "'")).strip().lower()
    for quote in QUOTED.findall(parent["text"]):
        if canon(quote) not in canon(para):
            hard.append("quoted text was changed")
            break
    req = parent.get("request_text")
    if req:
        outside_quotes = QUOTED.sub(" ", req)    # quoted text is checked above
        content = {w for w in tokens(outside_quotes) if len(w) > 3 and w not in STOP}
        if content and len(content & tokens(para)) / len(content) < (0.25 if written else 0.4):
            soft.append("the task request lost most of its content")
    return hard, soft


def qa_problems(parent, para_pref, written=False):
    """Returns a list of reasons a paraphrase of `parent` is suspicious. A written message
    (write mode) shares no wording with the template, so the checks that look for new
    words use stricter patterns, and its length is free."""
    probs = []
    orig = parent["text"]   # the whole message: the paraphrase rewrites all of it
    if norm(para_pref) == norm(orig):
        probs.append("identical to the original")
    ratio = len(para_pref) / max(1, len(orig))
    if not written and (ratio < 0.35 or ratio > 3.0):
        probs.append(f"length changed too much ({ratio:.1f}x)")
    scope_patterns = STRICT_SCOPE_PATTERNS if written else SCOPE_PATTERNS
    all_pattern = STRICT_ALL_PATTERN if written else ALL_PATTERN
    lasting_new = STRICT_LASTING if written else LASTING_PATTERN
    one_off_new = VERY_STRICT_ONE_OFF if written else STRICT_ONE_OFF
    preference_new = (r"\b(from now on|going forward|keep it (short|brief)|use bullet|no emojis)\b" if written else
                      r"\b(from now on|going forward|please (keep|use|write|make|be)|keep it|use bullet|no emojis)\b")

    # Each check compares the paraphrase with the original: it fires only when
    # a cue the original had is gone, or a cue it did not have appears.
    def lost(pattern):
        return has(pattern, orig) and not has(pattern, para_pref)

    def gained(pattern):
        return has(pattern, para_pref) and not has(pattern, orig)

    if not parent["has_preference"]:
        if gained(preference_new):
            probs.append("a no-preference message now sounds like a preference")
        return probs
    prefs = parent["preferences"]

    # every labeled concept must still be visible
    for c, v in sorted({(p["concept"], p["value"]) for p in prefs if p["concept"] != OTHER}):
        if lost(CONCEPT_PATTERNS[(c, v)]):
            probs.append(f"lost the {c}={v} preference")
        # negation checks compare with the original, so a message that already says
        # both "use emojis" and "no emojis" (a contrast or an exception) is not flagged
        emo, bul = r"emojis?|emoticons?|smileys?", r"bullets?|bulleted|lists?|points"
        if (c, v) == ("emoji", "use") and negated(emo, para_pref) and not negated(emo, orig):
            probs.append("emoji=use now sounds negated")
        if (c, v) == ("emoji", "avoid") and negated(emo, orig) and not negated(emo, para_pref):
            probs.append("emoji=avoid lost its negation")
        if (c, v) == ("format", "bullets") and negated(bul, para_pref) and not negated(bul, orig):
            probs.append("format=bullets now sounds negated")

    # every named scope must still be visible, and no new scope may appear
    for p in prefs:
        if p["scope_basis"] == "named_task" and lost(SCOPE_PATTERNS[p["scope"]]):
            probs.append(f"lost the scope ({p['scope']})")
        if p["scope_basis"] == "named_all" and lost(ALL_PATTERN):
            probs.append("lost the 'all tasks' scope")
    named = {p["scope"] for p in prefs if p["scope_basis"] in ("named_task", "named_all")}
    if "all" not in named and gained(all_pattern):
        probs.append("now sounds like it applies to all tasks")
    for task, pat in scope_patterns.items():
        if task != parent["task_context"] and task not in named and gained(pat):
            probs.append(f"now mentions another task ({task})")
            break

    # duration must still be visible (mixed messages rely on the evidence check instead)
    durations = {p["duration"] for p in prefs}
    if durations == {"one_off"}:
        if gained(lasting_new):
            probs.append("one-off now sounds lasting")
        elif lost(ONE_OFF_PATTERN):
            probs.append("lost the 'this time only' marker")
    elif durations == {"lasting"}:
        if gained(one_off_new):
            probs.append("lasting now sounds one-off")
        if any(p["duration_basis"] == "lasting_cue" for p in prefs) and lost(LASTING_PATTERN):
            probs.append("lost the 'from now on' marker")
    return probs


def evidence_problems(parent, para, it):
    """Rebuilds the preferences from the model's evidence and checks them.
    Returns (preferences, hard_problems, soft_problems). Hard problems cannot be
    overridden; soft ones (heuristics) can be accepted manually."""
    hard, soft = [], []
    prefs = parent["preferences"]
    ev = it.get("evidence")
    if not prefs:
        if ev:
            soft.append("a no-preference message came back with evidence")
        return [], hard, soft
    if not isinstance(ev, list) or len(ev) != len(prefs) or not all(isinstance(e, dict) for e in ev):
        return [], [f"evidence missing or not one entry per preference ({len(prefs)} needed)"], soft
    new = []
    for p, e in zip(prefs, ev):
        q = {k: p[k] for k in ("concept", "value", "scope", "duration")}
        for f, key in (("value_words", "value"), ("scope_words", "scope"),
                       ("duration_words", "duration"), ("update_words", "update")):
            typed = clean_words(str(e.get(key) or ""))
            if typed and find_words(para, typed) is None:
                hard.append(f"{p['concept']}: {key} words '{typed}' are not in the rewrite")
                typed = ""
            q[f] = exact_words(para, typed) if typed else ""
        if not q["value_words"] and not clean_words(str(e.get("value") or "")):
            hard.append(f"{p['concept']}: no words given for the preference itself")
        if q["update_words"] and q["duration"] != "lasting":
            q["update_words"] = ""
        sb, db, probs = infer_bases(q, parent["task_context"])
        hard += [f"{p['concept']}: {x}" for x in probs]
        q["scope_basis"], q["duration_basis"] = sb, db
        if bool(clean_words(p["scope_words"])) != bool(q["scope_words"]):
            soft.append(f"{p['concept']}: scope words " + ("dropped" if p["scope_words"] else "added"))
        if clean_words(p["duration_words"]) and not q["duration_words"]:
            soft.append(f"{p['concept']}: time words dropped")
        if clean_words(p["update_words"]) and not q["update_words"]:
            soft.append(f"{p['concept']}: the words saying it replaces an earlier preference are missing")
        new.append({k: q[k] for k in PREF_FIELDS})
    return new, hard, soft


# ---------------------------------------------------------------------------
# Step 1: batches
# ---------------------------------------------------------------------------
def covered_ids():
    """Ids that already have an answer in some reply file."""
    ids = set()
    for _, items in iter_replies():
        ids.update(str(it.get("id")) for it in items if isinstance(it, dict))
    return ids


# Each item gets a writing style, so the rewrites vary in register and length. The choice
# depends only on the item's id, so rebuilding the batches gives every item the same style.
STYLES = [("terse", 1.0), ("casual", 1.0), ("neutral", 1.5), ("formal", 1.5),
          ("background", 1.5), ("wordy", 1.0), ("second_language", 1.0), ("direct", 1.0)]


def style_for(item_id):
    h = int(hashlib.sha1(("style:" + item_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    total = sum(w for _, w in STYLES)
    acc = 0.0
    for name, weight in STYLES:
        acc += weight / total
        if h < acc:
            return name
    return STYLES[-1][0]


def selected(rec, fraction):
    h = int(hashlib.sha1(rec["id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < fraction


# Short label codes for write mode: plain-English descriptions got copied word for word.
WRITE_GLOSS = {
    ("length", "short"): "length: short", ("length", "detailed"): "length: detailed",
    ("format", "bullets"): "format: bullet points", ("format", "prose"): "format: prose, no lists",
    ("formality", "formal"): "tone: formal", ("formality", "casual"): "tone: casual",
    ("emoji", "use"): "emojis: include some", ("emoji", "avoid"): "emojis: none",
    ("edit_mode", "feedback_only"): "editing: comments only, keep the person's wording",
    ("edit_mode", "rewrite"): "editing: full rewrite",
}
# Suggested phrases, rotated by message id, so a few stock phrases do not dominate. Each
# lasting phrase matches LASTING_PATTERN and each one-off phrase matches ONE_OFF_PATTERN.
LASTING_HINTS = ["from now on", "going forward", "from here on out", "moving forward", "in the future",
                 "starting today", "from this point on", "for good", "by default", "every time",
                 "always", "from today onward", "for all future requests", "as a rule", "permanently"]
ONE_OFF_HINTS = ["just this once", "this time", "for this one", "only for this request", "right now",
                 "for now", "on this one", "just for today", "for this particular one", "only here",
                 "this round", "for the moment"]
UPDATE_HINTS = ["actually, I changed my mind", "scratch that", "on second thought", "forget what I said before",
                "I've rethought this", "let's change that", "never mind my earlier request", "correction",
                "I take that back", "new plan"]


# Topics for the requests that write mode makes up, and the people writing. Each message
# draws one of each from its id, so the same 91 template requests do not recur.
TUTORING_TOPICS = [
    "how photosynthesis works", "the causes of the French Revolution", "supply and demand",
    "list comprehensions in Python", "the Krebs cycle", "when to use the Spanish subjunctive",
    "probability with two dice", "Newton's three laws", "how the electoral college works",
    "how vaccines train the immune system", "musical intervals", "how tax brackets work",
    "plate tectonics", "SQL joins", "why the Sicilian Defense is popular in chess",
    "how the stock market sets prices", "climate feedback loops", "the structure of a Shakespearean sonnet",
    "derivatives in calculus", "how white blood cells fight infection", "the fall of the Roman Republic",
    "how interest on a car loan works", "aperture and shutter speed in photography", "how to read a nutrition label",
    "the water cycle", "overfitting in machine learning", "simple linear regression", "the origins of the Cold War",
    "the difference between mitosis and meiosis", "how to approach logic grid puzzles", "how the periodic table is organized",
    "reading Japanese hiragana", "why bread dough rises", "the separation of powers in the US Constitution",
    "opportunity cost", "p-values and hypothesis testing", "how airplane wings create lift", "what a black hole is",
    "iambic pentameter", "building a monthly budget", "how CRISPR changes DNA", "art of the Italian Renaissance",
    "series and parallel circuits", "the difference between mean and median", "the causes of World War I",
    "how volcanoes erupt", "recursion in programming", "Bayes' rule", "trade on the Silk Road", "what causes inflation",
    "how the heart pumps blood", "shortest paths in a graph", "utilitarianism", "how search engines rank pages",
    "the Greek myth of Persephone", "Impressionist painting", "the four tones of Mandarin", "adding fractions",
    "the steps of the scientific method", "how long short-term memory networks work", "the short stories of Chekhov",
    "formal logic and truth tables", "short selling", "the history of the bullet train",
    "formal and casual registers in Spanish", "how emoji are encoded in Unicode", "detailed balance in physics",
    "how credit scores are calculated", "the basics of the Python pandas library", "the Harlem Renaissance",
]

EMAIL_TOPICS = [
    "your landlord about a broken heater", "your landlord about renewing the lease", "your landlord about a late rent payment",
    "a professor about missing a class", "a professor about a recommendation letter", "a professor about joining their lab",
    "your manager about taking Friday off", "your manager about a project running late", "your manager about working from home",
    "a client about a missed deadline", "a client about an unpaid invoice", "a client about renewing a contract",
    "customer support about a refund", "customer support about a damaged order", "customer support about a billing error",
    "a coworker about covering a shift", "a coworker about a shared spreadsheet", "your team about a farewell lunch",
    "a friend about a weekend camping trip", "a friend about returning a borrowed book", "a friend about a surprise party",
    "your sister about holiday plans", "your parents about a family reunion", "your cousin about splitting a gift",
    "a recruiter about an interview time", "a recruiter about declining an offer", "a hiring manager after an interview",
    "your child's school office about an absence", "the school office about a field trip form",
    "a hotel about changing a booking", "a hotel about a lost jacket", "a conference organizer about dietary needs",
    "an event organizer about a ticket refund", "the city about a pothole", "the city about a parking permit",
    "a contractor about a kitchen quote", "a contractor about a repair that failed", "a plumber about a leaking pipe",
    "your soccer club about practice times", "a book club about the next meeting", "a choir director about missing rehearsal",
    "a vet clinic about moving an appointment", "an airline about a delayed bag", "a car dealer about a test drive",
    "a neighbor about a fallen tree branch", "a neighbor about a package delivered to them",
    "a museum about volunteering", "a library about a lost book", "a gym about freezing a membership",
    "a wedding venue about guest numbers", "a caterer about a menu change", "a photographer about delivery dates",
    "a mentor about a career question", "an old classmate about reconnecting", "a journal office about a submission",
    "a bank about a card that was declined", "an insurance company about a claim", "a tax preparer about missing forms",
    "a tenant about an upcoming inspection", "a supplier about a short delivery", "a customer about a delayed order",
    "the formal-wear rental shop about a suit fitting", "a film festival about short film submissions",
]

EDITING_TOPICS = [
    "a cover letter paragraph for a barista job", "a eulogy for a grandfather", "a lab report conclusion on enzyme activity",
    "a product review of wireless headphones", "a newsletter blurb for a running club", "a toast for a best friend's wedding",
    "the opening of a short story", "a college application essay paragraph", "a grant abstract on coral reef recovery",
    "a profile summary for a nurse's job page", "a restaurant menu description", "an apology note to a neighbor",
    "a README section for a small Python tool", "a conference talk abstract", "a blog post intro about hiking",
    "a policy memo summary", "a community bulletin announcement", "a resume bullet about leading a project",
    "a museum exhibit label", "a podcast episode description", "a real estate listing", "an op-ed paragraph on bike lanes",
    "a step in an assembly manual", "the first stanza of a poem", "meeting minutes for a neighborhood association",
    "a scholarship essay paragraph", "a customer complaint letter", "a speech for a retirement party",
    "a thesis abstract on urban heat islands", "a book report paragraph", "a fundraising appeal for an animal shelter",
    "a lab safety notice", "a personal statement opening", "an Etsy shop description", "a volunteer recruitment flyer",
    "a dissertation acknowledgments section", "a news article lede", "a travel blog paragraph about Lisbon",
    "the methods section of a survey study", "a letter to the editor about school funding", "a recipe introduction",
    "a project proposal summary", "a short bio for a conference program", "a formal invitation to a gala",
    "a caption for a long-exposure photo",
]

PERSONAS = [
    "a high-school history instructor", "a nursing student", "a small-business owner", "a retired engineer",
    "a PhD student in sociology", "a software developer", "a parent of two young kids", "a graduate student in chemistry",
    "a freelance graphic designer", "an international student", "a museum volunteer", "a project manager",
    "a paralegal", "a community college student", "a marketing intern", "a lab technician", "a startup founder",
    "a public librarian", "a farmer", "a physical therapist", "a night-shift security guard", "a real estate agent",
    "a high-school senior", "a postdoc in neuroscience", "a restaurant manager", "a city planner", "a journalist",
    "a pharmacist", "an accountant", "a piano instructor", "a retiree learning Spanish", "a construction foreman",
    "a data analyst", "an undergraduate economics major", "a social worker", "a pastry chef", "a flight attendant",
    "a policy researcher", "an electrician studying for a license", "a veterinary assistant", "a choir member",
    "a novelist working on a first book", "an HR coordinator", "a medical resident", "a stay-at-home parent going back to school",
]
TOPICS = {"tutoring": [f"a question about {t}" for t in TUTORING_TOPICS],
          "email": [f"an email to {t}" for t in EMAIL_TOPICS],
          "editing": [f"help editing {t}" for t in EDITING_TOPICS]}


def pick(options, key):
    return options[int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % len(options)]


def write_meaning(r):
    """The labels as short codes, with suggested time and revision phrases."""
    if not r["has_preference"]:
        return "no preference"
    hint = {"lasting": LASTING_HINTS[int(hashlib.sha1(("lasting:" + r["id"]).encode()).hexdigest()[:8], 16) % len(LASTING_HINTS)],
            "one_off": ONE_OFF_HINTS[int(hashlib.sha1(("one_off:" + r["id"]).encode()).hexdigest()[:8], 16) % len(ONE_OFF_HINTS)]}
    update = UPDATE_HINTS[int(hashlib.sha1(("update:" + r["id"]).encode()).hexdigest()[:8], 16) % len(UPDATE_HINTS)]
    parts = []
    for i, p in enumerate(r["preferences"], 1):
        what = WRITE_GLOSS.get((p["concept"], p["value"])) or f"other: {p['value']}"
        if p["duration"] == "one_off":
            applies = "only this message"
        elif p["scope"] == "all":
            applies = "every task"
        else:
            applies = f"{p['scope']} tasks"
        if clean_words(p["scope_words"]):
            note = "point at this one item" if p["duration"] == "one_off" else "name the task(s) in your own words"
        else:
            note = "no words naming a task"
        when = (f'time phrase: "{hint[p["duration"]]}" or a close variant' if clean_words(p["duration_words"])
                else "no time phrase")
        part = f"({i}) {what} | applies to: {applies} ({note}) | {when}"
        if clean_words(p["update_words"]):
            part += f' | replaces an earlier preference: "{update}" or a close variant'
        parts.append(part)
    return " ; ".join(parts)


def write_item(r):
    """A write-mode item: the labels, a topic or task, a chat situation, a style and a persona,
    but not the template sentence, so the model cannot lean on its wording."""
    item = {"id": r["id"], "meaning": write_meaning(r), "context": r["task_context"]}
    if r.get("request_text"):            # the template had a request: make up a new one on another topic
        item["topic"] = pick(TOPICS[r["task_context"]], "topic:" + r["id"])
    elif not r["has_preference"]:        # a hand-written hard negative: keep it, look-alike words included
        item["task"] = r["text"]
    item.update({"situation": situation_for(r["id"], r["has_preference"]), "style": style_for(r["id"]),
                 "persona": pick(PERSONAS, "persona:" + r["id"])})
    return item


def cmd_batches(args):
    items = read_jsonl(RAW / "template_items.jsonl")
    if not items:
        sys.exit("No template items. Run scripts/01_generate.py first.")
    done = covered_ids()
    todo = []
    for r in items:
        if not selected(r, args.fraction) or r["id"] in done:
            continue
        if args.mode == "write":
            todo.append(write_item(r))
            continue
        meaning = describe(r) + f" || the user is currently working on: {r['task_context']}"
        if not r["has_preference"]:
            meaning = "no formatting preference; this is just a request. Keep any quoted text unchanged."
        elif r.get("request_text"):
            meaning += " || the message also contains a task request: keep what it asks for"
        todo.append({"id": r["id"], "message": r["text"], "meaning": meaning, "style": style_for(r["id"])})

    # mix concepts and tasks within each batch, so the model sees variety
    random.Random(SEED).shuffle(todo)

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    for old in BATCH_DIR.glob("batch_*"):
        old.unlink()  # batches are rebuilt from scratch; replies are never deleted
    n_batches = 0
    for start in range(0, len(todo), args.batch_size):
        n_batches += 1
        chunk = todo[start:start + args.batch_size]
        name = f"batch_{n_batches:03d}"
        (BATCH_DIR / f"{name}.json").write_text(json.dumps(chunk, indent=1, ensure_ascii=False), encoding="utf-8")
        header = WRITE_HEADER if args.mode == "write" else PROMPT_HEADER
        prompt = header + json.dumps(chunk, indent=1, ensure_ascii=False)
        (BATCH_DIR / f"{name}_prompt.txt").write_text(prompt, encoding="utf-8")
    print(f"{len(todo)} messages still need a paraphrase ({len(done)} already answered).")
    print(f"Wrote {n_batches} batches of up to {args.batch_size} to {BATCH_DIR.relative_to(BATCH_DIR.parents[2])}/")
    if todo:
        # rough estimate: about 4 characters a token, plus 30% for current Claude tokenizers
        chars_in = sum(len(p.read_text(encoding="utf-8")) for p in BATCH_DIR.glob("batch_*_prompt.txt"))
        chars_out = sum(len(it.get("message") or it.get("task") or "") + 120 + 110 * it["meaning"].count("(")
                        for it in todo)
        tin, tout = chars_in / 4 * 1.3, chars_out / 4 * 1.3
        est = ", ".join(f"{m} about ${cost(m, tin, tout):.2f}" for m in PRICES)
        print(f"Estimated API use for these batches: {tin/1e6:.2f}M tokens in, {tout/1e6:.2f}M out ({est})")
        print("Current Claude models also think before answering, and those tokens count as output, "
              "so actual use can be up to about twice the output estimate.")


# ---------------------------------------------------------------------------
# Step 2a: API
# ---------------------------------------------------------------------------
def call_api(provider, model, base_url, key, prompt, temperature, max_tokens=32000, effort="low"):
    """Returns (text, input tokens, output tokens, stop reason)."""
    if provider == "anthropic":
        url = (base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages"
        # max_tokens covers thinking plus the answer: current Claude models think before
        # answering, and low effort keeps that short for a simple rewriting task.
        body = {"model": model, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}]}
        if effort and effort != "none":
            body["output_config"] = {"effort": effort}
        if temperature is not None:  # newer Claude models reject this setting, so it is sent only on request
            body["temperature"] = temperature
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
    else:  # any OpenAI-compatible server: OpenAI, Together, vLLM, Ollama, LM Studio
        url = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        body = {"model": model, "temperature": 0.9 if temperature is None else temperature,
                "messages": [{"role": "user", "content": prompt}]}
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read())
    usage = data.get("usage") or {}
    if provider == "anthropic":
        text = "".join(part.get("text", "") for part in data["content"] if part.get("type") == "text")
        return text, usage.get("input_tokens", 0), usage.get("output_tokens", 0), data.get("stop_reason")
    choice = data["choices"][0]
    stop = "max_tokens" if choice.get("finish_reason") == "length" else choice.get("finish_reason")
    return choice["message"]["content"], usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), stop


# List prices in USD per million tokens (input, output), checked 14 December 2026 at
# https://platform.claude.com/docs/en/about-claude/pricing . Used only for estimates.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}
USAGE = INTERIM / "paraphrase_usage.csv"
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"


def cost(model, tokens_in, tokens_out):
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    return tokens_in / 1e6 * pin + tokens_out / 1e6 * pout


def cmd_api(args):
    key = os.environ.get("COBALT_API_KEY", "")
    if not key and not args.base_url:
        sys.exit("Set COBALT_API_KEY first (see the top of this file). A local server needs --base-url.")
    model = args.model or os.environ.get("COBALT_MODEL")
    if not model and args.provider == "anthropic":
        model = DEFAULT_ANTHROPIC_MODEL
    if not model:
        sys.exit("Give a model name with --model (or set COBALT_MODEL).")
    REPLY_DIR.mkdir(parents=True, exist_ok=True)
    done = covered_ids()
    batches = sorted(BATCH_DIR.glob("batch_*.json"))
    if not batches:
        sys.exit("No batches. Run: python scripts/02_paraphrase.py batches")
    todo = [b for b in batches if not {it["id"] for it in json.loads(b.read_text(encoding="utf-8"))} <= done]
    waiting = len(todo)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{waiting} of {len(batches)} batches need an answer; sending {len(todo)} to {args.provider} model {model} ...")
    import threading
    lock = threading.Lock()
    totals = {"in": 0, "out": 0}
    new_file = not USAGE.exists()

    def log_usage(name, tin, tout):
        nonlocal new_file
        with lock:
            totals["in"] += tin
            totals["out"] += tout
            with open(USAGE, "a", encoding="utf-8") as f:
                if new_file:
                    f.write("batch,model,input_tokens,output_tokens,time\n")
                    new_file = False
                f.write(f"{name},{model},{tin},{tout},{time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    def work(batch_path):
        prompt = (BATCH_DIR / f"{batch_path.stem}_prompt.txt").read_text(encoding="utf-8")
        last = None
        for attempt in range(5):
            try:
                text, tin, tout, stop = call_api(args.provider, model, args.base_url, key, prompt,
                                                 args.temperature, args.max_tokens, args.effort)
                if stop == "max_tokens":  # the answer was cut off, so it cannot be read: keep nothing
                    log_usage(batch_path.stem, tin, tout)
                    return (f"{batch_path.stem}: cut off at the {args.max_tokens:,}-token output limit, so not saved. "
                            f"Rerun with a higher --max-tokens or a lower --effort.")
                mode = "_write" if prompt.startswith(WRITE_HEADER[:60]) else ""
                out = REPLY_DIR / f"{batch_path.stem}_{int(time.time())}{mode}.txt"
                out.write_text(text, encoding="utf-8")
                log_usage(batch_path.stem, tin, tout)
                return f"{batch_path.stem}: saved ({tin} tokens in, {tout} out)"
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code in (429, 500, 502, 503, 529):  # busy or rate-limited: wait and retry
                    last = f"HTTP {e.code}"
                    time.sleep(2 ** attempt * 5)
                    continue
                return f"{batch_path.stem}: HTTP {e.code} {detail}"
            except Exception as e:  # network hiccup: wait and retry
                time.sleep(2 ** attempt * 5)
                last = e
        return f"{batch_path.stem}: gave up after 5 tries ({last})"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for msg in pool.map(work, todo):
            print(msg)
    usd = cost(model, totals["in"], totals["out"])
    print(f"Tokens this run: {totals['in']:,} in, {totals['out']:,} out"
          + (f" (about ${usd:.2f} at list price)" if usd is not None and usd >= 0.01
             else " (under one cent at list price)" if usd is not None else ""))
    left = waiting - len(todo)
    if left:
        print(f"{left} batches left. Check this run first: python scripts/02_paraphrase.py import")
    else:
        print("Done. Next: python scripts/02_paraphrase.py import")


# ---------------------------------------------------------------------------
# Step 3: import
# ---------------------------------------------------------------------------
def extract_json_list(text):
    """Finds the JSON list in a model's answer, even inside ``` fences."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("no JSON list found")
    return json.loads(text[start:end + 1])


def iter_replies():
    if not REPLY_DIR.exists():
        return
    for path in sorted(REPLY_DIR.iterdir()):
        if path.suffix.lower() not in (".txt", ".json"):
            continue
        try:
            yield path, extract_json_list(path.read_text(encoding="utf-8-sig"))
        except Exception as e:
            print(f"WARNING: could not read {path.name}: {e}. Re-save it with only the JSON list.")


def phrase_report(accepted):
    """Prints the most common time phrases and three-word phrases among accepted messages,
    so a run that leans on a few stock phrases is easy to spot."""
    if not accepted:
        return
    times = Counter(clean_words(p["duration_words"]).lower() for r in accepted for p in r["preferences"]
                    if clean_words(p["duration_words"]))
    if times:
        total = sum(times.values())
        print("Most common time phrases:", ", ".join(f'"{t}" {n / total:.0%}' for t, n in times.most_common(5)))
    grams = Counter()
    for r in accepted:
        w = re.findall(r"[a-z']+", r["text"].lower())
        grams.update({" ".join(w[i:i + 3]) for i in range(len(w) - 2)})
    print("Most repeated three-word phrases (share of messages):",
          ", ".join(f'"{g}" {n / len(accepted):.0%}' for g, n in grams.most_common(5)))


def cmd_import(args):
    parents = {r["id"]: r for r in read_jsonl(RAW / "template_items.jsonl")}
    rescued = set()
    if FLAGGED.exists():
        rescued = {row["paraphrase_id"] for row in read_csv(FLAGGED) if row.get("keep", "").lower() in ("yes", "y")}

    accepted, flagged, seen = [], [], set()
    stats = Counter()
    for path, items in iter_replies():
        for it in items:
            if not isinstance(it, dict) or "id" not in it or "text" not in it:
                stats["malformed entry"] += 1
                continue
            parent = parents.get(str(it["id"]))
            if parent is None:
                stats["id not found (templates changed?)"] += 1
                continue
            para = str(it["text"]).strip()
            if not para:
                stats["empty text"] += 1
                continue
            text = para   # the rewrite is the whole message, request included
            pid = make_id("p", parent["id"], norm(text))
            if pid in seen:
                stats["duplicate paraphrase"] += 1
                continue
            seen.add(pid)
            new_prefs, hard, soft = evidence_problems(parent, para, it)
            rec = dict(parent)
            rec.update({"id": pid, "text": text, "preferences": new_prefs, "source": "paraphrase",
                        "parent_id": parent["id"], "kind": parent.get("kind"), "reply_file": path.name,
                        "style": style_for(parent["id"])})
            if not hard:
                hard = check_record(rec)
            written = path.stem.endswith("_write")
            req_hard, req_soft = request_problems(parent, para, written)
            hard += req_hard
            soft += qa_problems(parent, para, written) + req_soft
            if hard or soft:
                # every flagged row stays in the CSV, rescued ones too, so a "yes" in 'keep'
                # survives the next import and a rebuild from a fresh clone gives the same data
                flagged.append({"keep": "yes" if pid in rescued else "", "can_rescue": "no" if hard else "yes",
                                "paraphrase_id": pid, "problems": "; ".join(hard + soft),
                                "original": parent["text"], "paraphrase": para,
                                "evidence": json.dumps(it.get("evidence"), ensure_ascii=False),
                                "meaning": describe(parent), "task_context": parent["task_context"]})
            if hard or (soft and pid not in rescued):
                stats["flagged"] += 1
            else:
                accepted.append(rec)
                stats["accepted" + (" (rescued manually)" if soft else "")] += 1

    write_jsonl(ACCEPTED, accepted)
    write_csv(FLAGGED, flagged, ["keep", "can_rescue", "paraphrase_id", "problems", "original", "paraphrase",
                                 "evidence", "meaning", "task_context"])
    print("Import summary:", dict(stats))
    phrase_report(accepted)
    print(f"Accepted paraphrases: {len(accepted)}  -> {ACCEPTED.name}")
    print(f"Flagged for review:   {stats['flagged']}  -> {FLAGGED.name} (rescued rows stay listed with keep=yes)")
    reasons = Counter(p.split(" (")[0] for row in flagged for p in row["problems"].split("; "))
    if reasons:
        print("Most common problems:", ", ".join(f"{r} ({n})" for r, n in reasons.most_common(6)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batches", help="make paraphrase batches")
    b.add_argument("--fraction", type=float, default=0.75,
                   help="share of template messages to paraphrase (default 0.75; use about 0.25 when pasting by hand)")
    b.add_argument("--batch-size", type=int, default=30, help="items per batch (default 30; use 40 for pasting by hand)")
    b.add_argument("--mode", choices=["write", "rewrite"], default="write",
                   help="write: the model writes each message from its labels (default); "
                        "rewrite: the model rewords the template message")
    a = sub.add_parser("api", help="send batches to a model API")
    a.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic",
                   help="anthropic (default) is the Claude API; 'openai' covers any OpenAI-compatible "
                        "server (OpenAI, vLLM, Ollama)")
    a.add_argument("--model", help=f"model name (default for the Claude API: {DEFAULT_ANTHROPIC_MODEL})")
    a.add_argument("--limit", type=int, help="send only this many batches, e.g. --limit 1 to test first")
    a.add_argument("--base-url", help="server address for a non-default or local server")
    a.add_argument("--workers", type=int, default=4, help="parallel requests (default 4)")
    a.add_argument("--max-tokens", type=int, default=32000,
                   help="output limit per batch, thinking included (default 32000)")
    a.add_argument("--effort", choices=["low", "medium", "high", "none"], default="low",
                   help="thinking effort for the Anthropic API (default low; none leaves it unset)")
    a.add_argument("--temperature", type=float, default=None,
                   help="sampling temperature; not sent to the Anthropic API unless given "
                        "(newer Claude models reject it); 0.9 for OpenAI-compatible servers")
    sub.add_parser("import", help="check replies and save accepted paraphrases")
    args = ap.parse_args()
    {"batches": cmd_batches, "api": cmd_api, "import": cmd_import}[args.cmd](args)


if __name__ == "__main__":
    main()
