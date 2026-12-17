import json
import runpy
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


# Project paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "cobalt-data" / "data" / "final"

# Load teammate's existing label schema
SCHEMA = runpy.run_path(
    str(ROOT / "cobalt-data" / "scripts" / "common.py")
)

TASKS = SCHEMA["TASKS"]
CONCEPTS = SCHEMA["CONCEPTS"]
SCOPES = SCHEMA["SCOPES"]
DURATIONS = SCHEMA["DURATIONS"]
CONCEPT_TASKS = SCHEMA["CONCEPT_TASKS"]

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"

# Add a detection label for unsupported preferences
MODEL_CONCEPTS = {
    **CONCEPTS,
    "other": ["detected"]
}

# Generate all preference label combinations
LABELS = [
    (concept, value, scope, duration)
    for concept, values in MODEL_CONCEPTS.items()
    for value in values
    for scope in SCOPES
    for duration in DURATIONS
]

LABEL_TO_INDEX = {
    label: index
    for index, label in enumerate(LABELS)
}

NUM_LABELS = len(LABELS)

EVIDENCE_FIELDS = ["value", "scope", "duration"]


class PreferenceDataset(Dataset):

    def __init__(self, file_path, tokenizer, max_length=256):

        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load JSONL records
        with open(file_path, "r", encoding="utf-8") as file:
            self.records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        text = record["text"]
        task = record["task_context"]

        # Tokenize user message and current task
        encoding = self.tokenizer(
            text,
            text_pair=task,
            max_length=self.max_length,
            padding="max_length",
            truncation="only_first",
            return_offsets_mapping=True,
            return_tensors="pt"
        )

        # Initialize multi-label targets
        labels = torch.zeros(
            NUM_LABELS,
            dtype=torch.float32
        )

        # Identify valid preference combinations
        valid_mask = torch.tensor([
            (
                scope == "all"
                or scope in CONCEPT_TASKS[concept]
            )
            and (
                duration != "one_off"
                or scope == task
            )
            for concept, value, scope, duration in LABELS
        ], dtype=torch.bool)

        # Evidence targets: start and end token positions
        evidence = torch.full(
            (NUM_LABELS, len(EVIDENCE_FIELDS), 2),
            -100,
            dtype=torch.long
        )

        offsets = encoding["offset_mapping"][0].tolist()
        sequence_ids = encoding.sequence_ids()

        for preference in record["preferences"]:

            concept = preference["concept"]
            value = preference["value"]

            if concept == "other":
                value = "detected"

            label = (
                concept,
                value,
                preference["scope"],
                preference["duration"]
            )

            label_index = LABEL_TO_INDEX[label]

            labels[label_index] = 1.0

            spans = preference.get("spans", {})

            # Convert character spans into token positions
            for field_index, field in enumerate(EVIDENCE_FIELDS):

                if field not in spans:
                    # No explicit evidence: use CLS token
                    evidence[label_index, field_index] = 0
                    continue

                start, end = spans[field]

                matching_tokens = [
                    i
                    for i, (token_start, token_end)
                    in enumerate(offsets)
                    if sequence_ids[i] == 0
                    and token_end > start
                    and token_start < end
                ]

                if matching_tokens:
                    first = matching_tokens[0]
                    last = matching_tokens[-1]

                    # Ensure the evidence was not truncated
                    if offsets[first][0] <= start and \
                       offsets[last][1] >= end:

                        evidence[label_index, field_index, 0] = first
                        evidence[label_index, field_index, 1] = last

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "labels": labels,
            "valid_mask": valid_mask,
            "evidence": evidence
        }


# Test the Dataset and DataLoader
if __name__ == "__main__":

    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER,
        use_fast=True
    )

    train_dataset = PreferenceDataset(
        DATA_DIR / "train.jsonl",
        tokenizer
    )

    val_dataset = PreferenceDataset(
        DATA_DIR / "val.jsonl",
        tokenizer
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Number of labels:", NUM_LABELS)

    batch = next(iter(train_loader))

    print("\nBatch dimensions:")

    for key, value in batch.items():
        print(key, value.shape)

    print("\nDataLoader test complete.")
