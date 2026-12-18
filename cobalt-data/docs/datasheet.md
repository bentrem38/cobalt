# Datasheet: COBALT preference statements

This datasheet documents the dataset. It follows the standard datasheet
questions: why the dataset exists, what it contains, how it was made and
labeled, how its quality was checked, and where it falls short. Figures describe version
v1.2 and come from `data/final/validation_report.md`, `data/interim/paraphrase_usage.csv`
and `annotation/agreement_report.md`.

## Purpose

The dataset trains and tests COBALT's preference reader, which turns a user's message
into named response-style preferences, each with a scope (which task) and a duration
(this message only, or from now on). Its timelines test the full system for leakage and
adaptation.

## Composition

- Each message holds a list of preferences: 0, 1 or 2 in template and model-written
  messages, any number in human-written ones.
- Concepts and values: length (short, detailed), format (bullets, prose), formality
  (formal, casual), emoji (use, avoid), edit_mode (feedback_only, rewrite), and other (a
  free-text description, not scored by the checkers).
- Each preference has its own scope (tutoring, email, editing, all) and duration (one_off,
  lasting), plus its evidence: the words that set the value, scope and duration, and the
  rule (basis) applied.
- Message kinds: single 5,876, pair 1,326, contrast 329, override 324, mixed 251,
  negative 1,113, human-written 37
- Splits: train 5,708, val 1,768, test 1,743, test_human 37
- Sources: template 4,888, paraphrase 3,647, negative 684, human 37
- Preferences: 10,378 (length 2,178, format 1,746, formality 1,735, emoji 1,730,
  edit_mode 1,596, other 1,393); one-off 28.2%, for another task 16.5%
- Timelines: 40 timelines, 486 turns, 794 leakage checks

## Collection process

- Templates written by the authors, with drafting help from Claude. Phrase families are
  held out for validation and test, so those splits contain phrasings never seen in
  training.
- Paraphrases generated with Claude Sonnet 5.5 (`claude-sonnet-5-5`) on 14 and 15
  December 2026; the prompt is in `scripts/02_paraphrase.py`. Tokens used across the
  final run and two discarded pilot runs: 2,128,056 in, 3,297,468 out, about $37 (the
  final run alone: 1,174,174 in, 1,911,953 out, about $21.50). Of 4,200 messages
  requested, 15 were lost because one reply (`batch_089`) holds two answers and cannot be
  read. Automatic checks flagged 538 of the remaining 4,185; none were accepted after
  manual review, leaving 3,647.
- Human-written messages: 39 messages by 3 authors, written independently of the
  templates and labeled by their writers; two authors reviewed every label against the
  rules. 37 are scored. Two hold preferences that differ by subject within one task, which
  the labels cannot express; they are tagged `[beyond scheme]` and analyzed by hand. Six
  scored messages are tagged `[subject-level]`.

## Labeling rules

1. Only response-style preferences are labeled; content ("an email about our short
   film") is not a preference.
2. One of the five concepts is used when it fits; otherwise `other`, with a few words
   describing it as the value.
3. Each preference has its own scope and duration.
4. Scope: words naming a task category give that task; words covering everything give
   `all`; words pointing at one item, or no scope words, give the current task.
5. Duration: a "from now on" cue gives `lasting` and a "just this once" cue gives
   `one_off`. Without a cue, words pointing at one item give `one_off`, a named task
   category or "everything" gives `lasting`, and no scope words give `one_off`.
6. A cue at the start of a message covers every preference in it, unless a later clause
   has its own cue.
7. A one-off always belongs to the current task.
8. When the user hands over their own text to improve, the task is `editing`, even for an
   email draft; `edit_mode` applies only to editing.
9. Evidence words are copied exactly from the message.

## Quality

- Double annotation of 50 held-out messages. Cohen's kappa: scope 0.81, duration 0.70,
  concepts 0.68 to 1.00. Evidence word overlap between annotators: value 0.78, scope 0.45,
  duration 0.61. The annotators matched the dataset's labels exactly on 40 and 39 of the
  50 messages. Before scoring, entries that recorded a message without preferences as an
  `other` preference were corrected; no labeling decision was changed.
- Spot checks: 20 of 20 accepted paraphrases and 29 of 30 training messages judged
  correct; the exception was a question about the editing rule, not a labeling error.
- Validation errors at freeze: 0. Version tag: v1.2

## Known limitations

- Template and paraphrase text is synthetic; the human-written test set measures how far
  that matters.
- The scored concept set is fixed in advance (five concepts). Anything else is captured as
  `other` but cannot be checked in responses.
- The duration default (no cue and no scope words means one-off) is a design choice.
- The paraphrases come from one model family, so their wording may share its habits.
- Scope stops at the task. Real users also tie preferences to a subject or kind of request
  within a task ("when explaining linear algebra"); the human-written messages show this
  in 8 of 39 cases.
- The human-written test set is small (37 scored messages), so results on it are
  indicative rather than conclusive.
