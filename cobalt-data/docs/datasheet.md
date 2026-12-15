# Datasheet: COBALT preference statements

This datasheet documents the dataset. It follows the standard datasheet
questions: why the dataset exists, what it contains, how it was made and
labeled, how its quality was checked, and where it falls short. The blanks (___) are
figures known only once the dataset is frozen. They come from
`data/final/validation_report.md`, `data/interim/paraphrase_usage.csv` and
`annotation/agreement_report.md`.

## Purpose

The dataset trains and tests COBALT's preference reader, which turns a user's message
into named response-style preferences, each with a scope (which task) and a duration
(this message only, or from now on). Its timelines test the full system for leakage and
adaptation.

## Composition

- Each message holds a list of preferences: 0, 1 or 2 in template messages, any number in
  human-written ones.
- Concepts and values: length (short, detailed), format (bullets, prose), formality
  (formal, casual), emoji (use, avoid), edit_mode (feedback_only, rewrite), and other (a
  free-text description, not scored by the checkers).
- Each preference has its own scope (tutoring, email, editing, all) and duration (one_off,
  lasting), plus its evidence: the words that set the value, scope and duration, and the
  rule (basis) applied.
- Message kinds: single ___, pair ___, contrast ___, override ___, mixed ___, negative ___
- Splits: train ___, val ___, test ___, test_human ___
- Sources: template ___, paraphrase ___, negative ___, human ___
- Timelines: ___ timelines, ___ turns, ___ leakage checks

## Collection process

- Templates written by ___. Phrase families are held out for validation and test, so
  those splits contain phrasings never seen in training.
- Paraphrases generated with ___ on ___ (date); the prompt is in
  `scripts/02_paraphrase.py`. Tokens used: ___ in, ___ out, about $___. Automatic checks
  flagged ___ of ___; ___ were accepted after manual review.
- Human-written messages: ___ messages by ___ authors, written independently of the
  templates.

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

- Double annotation of ___ messages. Cohen's kappa: scope ___, duration ___, concepts ___
  to ___. Evidence word overlap between annotators: value ___, scope ___, duration ___.
- Spot checks: ___ of ___ accepted paraphrases and ___ of ___ training messages judged correct.
- Validation errors at freeze: 0. Version tag: ___

## Known limitations

- Template and paraphrase text is synthetic; the human-written test set measures how far
  that matters.
- The scored concept set is fixed in advance (five concepts). Anything else is captured as
  `other` but cannot be checked in responses.
- The duration default (no cue and no scope words means one-off) is a design choice.
- The paraphrases come from one model family, so their wording may share its habits.
