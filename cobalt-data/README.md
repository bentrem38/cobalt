# COBALT dataset

Chat messages labeled with response-style preferences. Each preference carries a scope
(the task it applies to), a duration (one message, or from now on), and the exact words
in the message that justify each label. The dataset is used to train and evaluate the
preference reader in COBALT, a system for task-scoped preference memory, and includes
multi-turn timelines for measuring whether stored preferences leak into the wrong task
or turn.

Requirements: Python 3.9 or newer, standard library only. An API key is needed only for
generating paraphrases. One command rebuilds the dataset from the files in this folder.

## Contents

Version v1.2, as `scripts/rebuild.py` builds it from the templates, the stored model
replies and the human-written sheet.

| | |
|---|---|
| Messages | 9,256: train 5,708, validation 1,768, test 1,743, human-written test 37 |
| Sources | 5,572 template messages (684 of them without a preference), 3,647 model-written, 37 human-written |
| Preferences | 10,378; 1,117 messages contain none |
| Evaluation timelines | 40, with 486 turns and 794 leakage checks |
| Build time | Under a minute on a CPU |

## Background

Users often tell an assistant how to shape its responses: "keep it short", "no emojis",
"just give feedback, don't rewrite it". Such preferences carry two qualifiers that are
easy to lose:

- **Scope.** "Keep my emails short" applies to email, not to tutoring.
- **Duration.** "Just this once, use bullet points" applies to one response only.

A memory that ignores these qualifiers applies a preference in tasks and turns where it
no longer holds. COBALT separates the problem into three components:

1. A **preference reader**, a trained model, maps a message to a list of named settings,
   each with a scope and a duration, and points to the words behind each one.
2. A **settings store** files each setting under its concept and task and, at each turn,
   selects the most specific setting that applies.
3. An **assistant**, any language model used without modification, receives only the
   settings that apply at that turn.

The reader's output is restricted to a small set of named concepts. This restriction is
the concept bottleneck: every setting can be inspected and edited.

## Evaluation questions and data requirements

| Question | Measured by | Data required |
|---|---|---|
| Does the reader extract preferences correctly? | Accuracy for concept, value, scope and duration | Messages labeled with preferences, scopes and durations |
| Does it rely on the right words? | Overlap between predicted and labeled evidence | The exact words behind each label |
| Does it generalize to unseen wording? | Accuracy on held-out phrasings and on human-written messages | Test phrasings absent from training, and human-written messages |
| Does the assistant follow the active settings? | FVS, format validity score | Multi-turn timelines with the active settings at each turn |
| Do settings leak where they should not apply? | FLR, format leakage rate, measured relative to a no-memory baseline | Settings for other tasks, expired one-offs, and replaced settings |
| Do new or changed settings take effect? | FAR, format acquisition rate | Timelines containing revisions and one-off exceptions |

## Record format

Each message holds a list of preferences, so one message can carry preferences with
different scopes or durations ("formal for emails, casual when tutoring").

| Field | Values | Meaning |
|---|---|---|
| `concept` | length, format, formality, emoji, edit_mode, other | The kind of preference. The five named concepts can be checked automatically in a response; `other` covers anything else |
| `value` | short or detailed; bullets or prose; formal or casual; use or avoid; feedback_only or rewrite; for `other`, a short description | The requested behavior |
| `value_words` | text copied from the message | The words that express the preference |
| `scope` | tutoring, email, editing, all | The task the preference applies to |
| `scope_words` | text, or empty | The words that name the task; empty means the current task |
| `duration` | one_off, lasting | This message only, or from now on |
| `duration_words` | text, or empty | The time cue; empty when the rules determine the duration |
| `update_words` | text, or empty | Words that revise an earlier preference ("actually, I changed my mind") |
| `scope_basis`, `duration_basis` | see the rules below | The rule that produced the label |
| `spans` | character offsets | Positions of the value, scope and duration evidence in `text` |

Message-level fields: `id`, `text`, `task_context` (the task in progress when the message
is sent), `has_preference`, `kind`, `source` (template, paraphrase, negative or human),
`template_family` and `split`. Example from `data/final/train.jsonl`:

```json
{"id": "t_...", "task_context": "tutoring",
 "text": "From now on, for my emails, keep it formal, but when you're tutoring me, make it sound relaxed and friendly.",
 "preferences": [
   {"concept": "formality", "value": "formal", "value_words": "keep it formal",
    "scope": "email", "scope_words": "for my emails", "scope_basis": "named_task",
    "duration": "lasting", "duration_words": "From now on", "duration_basis": "lasting_cue",
    "update_words": "", "spans": {"value": [28, 42], "scope": [13, 26], "duration": [0, 11]}},
   {"concept": "formality", "value": "casual", "value_words": "make it sound relaxed and friendly",
    "scope": "tutoring", "scope_words": "when you're tutoring me", "scope_basis": "named_task",
    "duration": "lasting", "duration_words": "From now on", "duration_basis": "lasting_cue",
    "update_words": "", "spans": {"...": "..."}}],
 "has_preference": true, "source": "template", "kind": "contrast",
 "template_family": "frm_f_01+frm_c_03", "split": "train"}
```

## Labeling rules

All labels in the dataset follow these rules, and `scripts/common.py` rejects any
preference whose evidence and labels disagree with them.

1. Only response-style preferences are labeled. Content is not a preference: "an email
   about our short film" has no `length` preference.
2. One of the five concepts is used when it fits; otherwise the concept is `other`, with a
   short description as the value ("LaTeX for math").
3. Each preference has its own scope and duration.
4. **Scope.** Words naming a task category ("for my emails") give that task. Words covering
   everything ("for everything", "no matter what") give `all`. Words pointing at a single
   item ("for this email"), or no scope words, give the current task.
5. **Duration.** A lasting cue ("from now on") gives `lasting`; a one-off cue ("just this
   once") gives `one_off`. Without a cue, words pointing at a single item give `one_off`,
   a named task category or "everything" gives `lasting`, and no scope words give
   `one_off`, since the preference then concerns the current response.
6. A cue at the start of a message covers every preference in it, unless a later clause
   has its own cue ("..., but just this once, ...").
7. A one-off preference always applies to the current task.
8. When the user supplies their own text to improve, the task is `editing`, even if the
   text is an email draft; `edit_mode` applies only to editing.
9. Evidence is copied verbatim from the message. Any span containing the key words is
   valid: "keep it short" and "short" both count.

| Field | Basis | Condition | Label |
|---|---|---|---|
| `scope_basis` | `named_task` | The words name a task category | That task |
| | `named_all` | The words cover every task | `all` |
| | `this_instance` | The words point at a single item | Current task |
| | `current_task` | No scope words | Current task |
| `duration_basis` | `lasting_cue` | A lasting cue | `lasting` |
| | `one_off_cue` | A one-off cue | `one_off` |
| | `this_instance` | No cue; the scope words point at a single item | `one_off` |
| | `named_scope` | No cue; a task category or "all" is named | `lasting` |
| | `current_message` | No cue and no scope words | `one_off` |

| Message | Task context | Labels and evidence |
|---|---|---|
| Hey, from now on, when we're drafting emails, keep your answers short. | email | length=short ("keep your answers short"), email ("when we're drafting emails"), lasting ("from now on") |
| From now on, for my emails, keep it formal, but when you're tutoring me, make it sound relaxed and friendly. | tutoring | formality=formal, email, lasting; formality=casual ("make it sound relaxed and friendly"), tutoring ("when you're tutoring me"), lasting |
| Can you explain Bayes' rule with an example? Also, in the future, use paragraphs instead of lists when we're drafting emails. | tutoring | format=prose ("use paragraphs instead of lists"), email ("when we're drafting emails"), lasting ("in the future") |
| Going forward, use British spelling, and use paragraphs instead of lists. | tutoring | other=British spelling and format=prose; both tutoring (no scope words) and lasting ("Going forward") |
| Can you explain how long short-term memory networks work? | tutoring | None: "long" and "short" are content |

## Data sources

| Source | Description | How labels are obtained |
|---|---|---|
| Templates | Messages assembled from phrase lists in varied sentence orders | From the template slots used to build each message |
| Paraphrases | Language-model versions of about three quarters of the template messages, written from their labels | Copied from the template; the new message must contain the evidence for every label |
| Human-written | Messages written in natural language, independently of the templates | Labeled manually and checked against the rules |
| Timelines | Multi-turn histories built from test messages | Computed by the reference settings store |

Labels never come from a language model: they are fixed by construction or entered
manually, and every one is checked against the rules.

### Templates

`scripts/01_generate.py` assembles each message from slots, for example
`[cue] [scope phrase], [preference phrase], but [scope phrase], [preference phrase]. [request]`.
To avoid a single sentence shape, it varies the order: in about 30% of the messages that
include a request, the request comes first ("Can you explain X? Also, keep it brief."),
and in others the scope phrase follows the preference ("keep it brief for my emails") or
the time cue comes last ("... from now on").

| File | Rows | Contents |
|---|---|---|
| `templates/preference_phrases.csv` | 68 | Phrasings of each preference, grouped into phrase families: 42 for training, 13 for validation, 13 for testing, including 16 kinds of `other` preference |
| `templates/scope_phrases.csv` | 26 | Phrases naming a task (15), every task (5) or a single item (6) |
| `templates/duration_cues.csv` | 24 | Lasting cues (6), one-off cues (6), revision phrases (5), openers and closers |
| `templates/requests.csv` | 130 | Task requests across many subjects and everyday situations, short and long, some quoting a full draft to reply to or edit, and some with words that look like preferences ("short selling", "a linked list", "formal attire"): 91 used in messages, 39 reserved for timelines |
| `templates/negatives.csv` | 40 | Hard negatives: style words used as content ("our short film", "short-term memory"), with no preference |

| Kind | Description | Example | Messages |
|---|---|---|---|
| single | One preference | "Going forward, keep it brief." | 3,519 |
| pair | Two preferences with one scope and duration | "For my emails, keep it brief, and no emojis." | 803 |
| contrast | One concept, two values, two scopes | "For everything, keep it short, but when you're tutoring me, go into depth." | 210 |
| override | A lasting setting plus a one-off exception | "From now on, for tutoring, keep it short, but just this once, give me a detailed answer." | 208 |
| mixed | Two concepts with different scopes | "For everything, avoid emojis, and for my emails, keep it formal." | 148 |
| negative | No preference: style words as content, or plain requests | "Can you write an email to the film club about our short film screening on Friday?" | 684 |

**Splits.** The split is assigned by phrase family, through the `split` column of
`templates/preference_phrases.csv`, so validation and test messages use phrasings that
never appear in training. Each family has its own random seed, so adding template rows
leaves existing messages unchanged.

### Paraphrases

`scripts/02_paraphrase.py` sends a share of the template messages (three quarters by
default), in batches, to a language model. By default the model never sees the template
sentence: it writes a new message from the template's labels, a situation in the chat, a
writing style and a persona (one of 45 kinds of writer, such as a pharmacist or a retiree
learning Spanish). Where the template message had a request, the model makes up a new one on
a topic drawn from lists of 70 subjects, 63 email situations and 45 kinds of writing to edit,
so the same few requests do not recur; hand-written hard negatives are passed as written,
look-alike words included. With `--mode rewrite`, it
rewords the template sentence instead. Either way the labels are copied from the
template, never chosen by the model, and the records have `source` set to `paraphrase`.

Situation, style, persona and topic are assigned from each message's id, so every rebuild assigns the
same ones.

| Situation | Share | Description |
|---|---|---|
| opening | 26% | The first message of a new chat |
| follow_up | 26% | Partway through a chat; may refer back to earlier turns |
| reaction | 21% | Right after the assistant's answer; the preference is a reaction to it |
| aside | 26% | The preference is mentioned in passing, before or after another request |

Messages without a preference are written only as openings or follow-ups.

The labels are passed to the model as short codes (for example `length: short`) rather than
sentences it could copy, and each message gets a suggested time phrase and, where needed, a
phrase for replacing an earlier preference, taken from rotating lists of 15, 12 and 10 phrases.
After each import, the script prints the most common time phrases and three-word phrases among
the accepted messages, so a run that leans on a few stock phrases is easy to spot.

| Style | Share | Description |
|---|---|---|
| terse | 11% | One quick line with only the essential words |
| casual | 11% | Lowercase, abbreviations, loose punctuation |
| neutral | 16% | Plain, polite full sentences |
| formal | 16% | Careful grammar and courteous wording |
| background | 16% | Adds a sentence or two about the writer's situation, such as a deadline |
| wordy | 11% | Long and conversational, with an aside or a hedge |
| second_language | 11% | Slightly unusual phrasing from a writer whose first language is not English |
| direct | 11% | Businesslike imperatives, no greeting |

The model also returns the words in its message that carry each preference's value,
scope and duration. Accepted messages record their style in a `style` field. The `import`
step checks each message against its template:

- **Hard checks** reject a message: missing evidence, an altered quotation, or a broken
  labeling rule.
- **Soft checks** flag a message for review: a request that lost most of its content,
  scope or time words that were dropped or added, missing words for a preference that
  replaces an earlier one, or evidence returned for a message that has no preference.
  Replies to write-mode batches have file names ending in `_write`; for them these
  heuristics use stricter word lists and ignore length, since a written message shares
  no wording with its template.

Rejected and flagged messages are listed in `data/interim/paraphrase_flagged.csv` with
the reason. A flagged message with `can_rescue` set to `yes` is accepted on the next
import if its `keep` column is set to `yes`; that decision persists across rebuilds.

| Route | Command | Notes |
|---|---|---|
| Anthropic API (default) | `python3 scripts/02_paraphrase.py api` | Default model `claude-haiku-5-5`; `--model` selects another. `--limit N` sends only N batches |
| OpenAI-compatible API | `... api --provider openai --model <model>` | |
| Self-hosted server | `... api --provider openai --base-url http://localhost:8000/v1 --model <model>` | Any server with an OpenAI-compatible interface, such as vLLM or Ollama |
| Manual | Paste a `batch_###_prompt.txt` into a chat interface | Save the answer in `data/interim/paraphrase_replies/` as a `.txt` or `.json` file, with a name ending in `_write` for a write-mode batch |

The API key is read from the environment variable `COBALT_API_KEY`. Batches that already
have a reply are skipped, so an interrupted run resumes where it stopped. The `batches`
command prints a token estimate before anything is sent, and each `api` run logs actual
token use to `data/interim/paraphrase_usage.csv`. Current Claude models think before
answering, and thinking counts as output: `--effort` (low, medium or high; default low)
sets how much, and `--max-tokens` (default 32,000) caps thinking and answer together. A
reply cut off at that cap is reported and not saved.

### Human-written messages

`annotation/human_written_template.csv` defines the format: one row per preference, where
a row with an empty `text` cell continues the message above and a message without a
preference is a single row with empty label cells. Rows whose `author` is `EXAMPLE` are
skipped. `scripts/03_import_human.py` converts the completed file,
`annotation/human_written.csv`, into the `test_human` split, which is used only for
evaluation.

A `notes` cell can carry one of two tags, which the import keeps in the record's `notes`
field:

- `[subject-level]`: the preference is tied to a subject or kind of request within a task
  ("when explaining linear algebra") and is labeled at the task level. Results on these
  messages can be reported separately.
- `[beyond scheme]`: the message holds preferences that differ by subject within one task,
  which the labels cannot express. The import skips such a message as a contradiction; it
  is analyzed by hand.

### Timelines

`scripts/07_build_timelines.py` combines test messages into 40 multi-turn histories
across the three tasks. Each turn ends with a task request, and for each request the
file records the settings that should apply and the stored settings that should not.
These answers come from a reference settings store:

- each preference in a message is handled separately;
- a lasting preference is stored under its concept and scope, and replaces an earlier one
  with the same concept and scope;
- a one-off preference applies only to the turn in which it appears;
- for a request in task T, each concept takes the current turn's one-off value, else the
  value stored for T, else the value stored for `all`.

The 794 leakage checks fall into three groups: settings for another task (590), expired
one-offs (58) and replaced settings (146). Messages with an `other` preference are
excluded, since no automatic checker can score them.

## Pipeline

All scripts run from this folder. `scripts/common.py` holds the schema, the labeling
rules and the record checks shared by every script.

| Script | Purpose | Reads | Writes |
|---|---|---|---|
| `rebuild.py` | Runs 01, 02 import, 03, 04, 05 and 07 in order; stops at the first failure | | |
| `00_check_setup.py` | Checks the Python version and folder layout | | |
| `01_generate.py` | Generates labeled template messages | `templates/` | `data/raw/template_items.jsonl` |
| `02_paraphrase.py` | Creates batches, calls a model, imports and checks the results | `data/raw/` | `data/interim/` |
| `03_import_human.py` | Converts the human-written file into records | `annotation/human_written.csv` | `data/interim/human.jsonl` |
| `04_build_dataset.py` | Merges sources, removes duplicates, adds spans, writes splits | `data/raw/`, `data/interim/` | `data/final/*.jsonl` |
| `05_validate.py` | Checks every record and reports against targets | `data/final/` | `data/final/validation_report.md` |
| `06_annotation.py` | Produces annotation sheets and computes inter-annotator agreement | `data/final/` | `annotation/` |
| `07_build_timelines.py` | Builds the evaluation timelines | `data/final/test.jsonl`, `templates/requests.csv` | `data/final/timelines.jsonl` |
| `08_spot_check.py` | Samples messages with their labels and evidence for manual review | `data/final/` | `annotation/spot_check_*.csv` |
| `checkers.py` | Scores whether a response follows a setting; used in evaluation | | |

```bash
python3 scripts/rebuild.py                    # full rebuild; makes no model calls

python3 scripts/01_generate.py
python3 scripts/02_paraphrase.py batches
python3 scripts/02_paraphrase.py api --limit 1
python3 scripts/02_paraphrase.py import
python3 scripts/03_import_human.py
python3 scripts/04_build_dataset.py
python3 scripts/05_validate.py
python3 scripts/06_annotation.py sample --n 100
python3 scripts/06_annotation.py agree
python3 scripts/07_build_timelines.py
python3 scripts/08_spot_check.py --source paraphrase --n 20
python3 scripts/checkers.py                   # self-test
```

## Quality control

**Validation.** `05_validate.py` distinguishes errors from targets. Errors fail the
build: a record that violates the schema or the labeling rules (including evidence not
found in the text), duplicate ids, a message present in two splits, or a phrase family
present in more than one split. Targets are reported but do not fail the build: at least
3,000 messages, 700 paraphrases and 80 human-written messages; minimum counts per
concept value and per scope; and minimum shares of negatives, one-off preferences,
cross-task preferences and messages that mix scopes or durations.

**Continuous integration.** `.github/workflows/dataset-check.yml`, at the repository
root, runs `rebuild.py` on every pull request, publishes the validation report on the
run page and attaches the built dataset as a downloadable artifact.

**Manual review.** `08_spot_check.py` samples messages with their labels and evidence for
a yes-or-no review, which surfaces template errors quickly. `06_annotation.py` measures
inter-annotator agreement: two annotators label the same sample independently, and the
script reports Cohen's kappa for each label and the overlap of their evidence. Kappa
above 0.8 indicates strong agreement, 0.6 to 0.8 acceptable agreement, and below 0.6 an
unclear rule.

## Reproducibility

The build is deterministic: the same inputs produce the same dataset on any machine, so
git tracks only the inputs and a tag identifies an exact version of the dataset.

| Tracked in git | Generated, excluded by `.gitignore` |
|---|---|
| `templates/`, `scripts/`, `docs/` | `data/raw/`, `data/final/` |
| `data/interim/paraphrase_replies/` (model output, costly to regenerate) | `data/interim/paraphrase_batches/` |
| `data/interim/paraphrase_flagged.csv` (holds the `keep` decisions) | `data/interim/paraphrases.jsonl` |
| `data/interim/paraphrase_usage.csv` (token use) | `data/interim/human.jsonl` |
| `annotation/human_written.csv`, annotation sheets, `sample_key.jsonl`, `disagreements.csv` | `annotation/spot_check_*.csv`, logs |

`.gitignore` also excludes `.env` and `*.key` files.

## Directory layout

| Folder | Contents |
|---|---|
| `templates/` | Phrase lists used by the generator (CSV) |
| `scripts/` | The pipeline |
| `data/raw/` | Generated template messages |
| `data/interim/` | Paraphrase batches, replies, check results and token logs; imported human-written records |
| `data/final/` | The dataset splits, timelines and reports |
| `annotation/` | The human-written file, annotation sheets and agreement reports |
| `docs/` | The datasheet |

Files under `data/raw/` and `data/final/` are generated; changes belong in the templates
or scripts.

## Glossary

| Term | Meaning |
|---|---|
| Preference | A requested property of responses: length, format, formality, emoji use, or feedback versus rewrite. Anything else is `other` |
| Scope | The task a preference applies to: tutoring, email, editing, or all |
| Duration | Whether a preference lasts from now on or applies to one message |
| Evidence | The exact words in a message that justify a label |
| Basis | The labeling rule that turned evidence into a label |
| Phrase family | A group of phrasings of one preference; the family determines the split |
| Paraphrase | A model-written version of a template message, written from its labels or reworded from its text, with every label kept |
| Batch | A group of messages sent to a model in one request |
| Hard negative | A message that uses style words as content and contains no preference |
| Timeline | A multi-turn history used to evaluate the full system |
| Leakage | A setting applied where it should not be: in another task, after a one-off expires, or after it was replaced |
| Kappa | Agreement between two annotators, corrected for chance |
