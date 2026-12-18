"""
model.py - the preference reader: a pretrained encoder with two heads.

    message + task  ->  encoder  ->  slot head:     one class per slot (the 42 named settings)
                                 ->  evidence head: a BIO tag per token (value/scope/duration/update words)

The slot head is the concept bottleneck: everything the settings store receives is
a choice among named values in named slots, with a confidence for each.

Input format: the tokenizer gets a pair, ("task: <task>", message). The task matters
because a preference with no scope words applies to the current task (rule 4).

Main entry points
-----------------
ReaderModel             the torch module (used by train.py)
collate(...)            tokenizes a batch and builds the targets
predict(...)            runs a model over examples, returns slots, confidences, evidence
Reader.load(dir)        loads a saved checkpoint for use elsewhere:
    reader = Reader.load("/home/bptremblay/cobalt/checkpoints/reader/seed0")
    reader.read("From now on keep my emails short.", "tutoring")
    -> [{"concept": "length", "value": "short", "scope": "email",
         "duration": "lasting", "confidence": 0.98}]
"""
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from cobalt.reader.data import (NUM_CLASSES, SLOTS, TAGS, allowed_mask, decode_slots,
                                tags_to_spans, token_tags)

MAX_CLASSES = max(NUM_CLASSES)
# CLASS_MASK[i, k] is True when slot i has a class k ("other" slots have only 2 classes)
CLASS_MASK = torch.tensor([[k < n for k in range(MAX_CLASSES)] for n in NUM_CLASSES])


def task_prefix(task):
    return f"task: {task}"


class ReaderModel(nn.Module):
    def __init__(self, encoder_name, dropout=0.1):
        super().__init__()
        # Always train in 32-bit. Some checkpoints (DeBERTa-v3 included) are stored in
        # 16-bit, and recent transformers versions keep that precision on load; training
        # 16-bit weights directly overflows and the loss becomes nan.
        self.encoder = AutoModel.from_pretrained(encoder_name, dtype=torch.float32)
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        # slot head reads [first token ; mean of all tokens]
        self.slot_head = nn.Linear(2 * h, len(SLOTS) * MAX_CLASSES)
        self.tag_head = nn.Linear(h, len(TAGS))
        self.register_buffer("class_mask", CLASS_MASK.clone(), persistent=False)
        self.uses_token_types = getattr(self.encoder.config, "type_vocab_size", 0) > 0

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if self.uses_token_types and token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        hidden = self.encoder(**kwargs).last_hidden_state            # B x T x h
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        pooled = torch.cat([hidden[:, 0], mean], dim=-1)
        slot_logits = self.slot_head(self.dropout(pooled)).float()
        slot_logits = slot_logits.view(-1, len(SLOTS), MAX_CLASSES)
        slot_logits = slot_logits.masked_fill(~self.class_mask, -1e4)   # B x S x C
        tag_logits = self.tag_head(self.dropout(hidden)).float()      # B x T x tags
        return slot_logits, tag_logits

    def head_parameters(self):
        return list(self.slot_head.parameters()) + list(self.tag_head.parameters())

    def encoder_parameters(self):
        return list(self.encoder.parameters())


def loss_fn(slot_logits, tag_logits, slot_targets, tag_targets, tag_weight=1.0):
    # summed over the slots (not averaged), so the rare filled slots are not drowned
    # out by the many empty ones; averaged over the batch
    slot_loss = nn.functional.cross_entropy(
        slot_logits.reshape(-1, MAX_CLASSES), slot_targets.reshape(-1),
        reduction="sum") / slot_targets.shape[0]
    tag_loss = nn.functional.cross_entropy(
        tag_logits.reshape(-1, len(TAGS)), tag_targets.reshape(-1), ignore_index=-100)
    return slot_loss + tag_weight * tag_loss, slot_loss.detach(), tag_loss.detach()


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------
def collate(tokenizer, examples, max_length):
    """Tokenizes a list of examples (from data.to_example, or dicts with task and text).
    Returns tensors plus each token's character offsets in the message (None for the
    task prefix, special tokens and padding)."""
    enc = tokenizer([task_prefix(e["task"]) for e in examples], [e["text"] for e in examples],
                    truncation="only_second", max_length=max_length, padding=True,
                    return_offsets_mapping=True, return_tensors="pt")
    offsets = []
    for i in range(len(examples)):
        seq = enc.sequence_ids(i)
        offs = enc["offset_mapping"][i].tolist()
        offsets.append([tuple(o) if s == 1 else None for o, s in zip(offs, seq)])
    batch = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    if "token_type_ids" in enc:
        batch["token_type_ids"] = enc["token_type_ids"]
    if "slots" in examples[0]:
        batch["slot_targets"] = torch.tensor([e["slots"] for e in examples])
        batch["tag_targets"] = torch.tensor([token_tags(o, e["evidence"]) for o, e in zip(offsets, examples)])
    return batch, offsets


@torch.no_grad()
def predict(model, tokenizer, examples, max_length=192, batch_size=64, device="cpu"):
    """Returns one dict per example: slot class indices (one-off mask applied),
    each slot's confidence, and the predicted evidence spans."""
    model.eval()
    allowed_by_task = {}
    out = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        batch, offsets = collate(tokenizer, [{"task": e["task"], "text": e["text"]} for e in chunk], max_length)
        inputs = {k: v.to(device) for k, v in batch.items()}
        with autocast(device):
            slot_logits, tag_logits = model(**inputs)
        for i, e in enumerate(chunk):
            if e["task"] not in allowed_by_task:
                allowed_by_task[e["task"]] = torch.tensor(allowed_mask(e["task"]), device=slot_logits.device)
            logits = slot_logits[i].clone()
            logits[~allowed_by_task[e["task"]], 1:] = -1e4   # no one-offs for other tasks
            probs = logits.softmax(-1)
            conf, labels = probs.max(-1)
            tags = tag_logits[i].argmax(-1).tolist()
            out.append({
                "slots": labels.tolist(),
                "confidence": conf.tolist(),
                "evidence": tags_to_spans(offsets[i], tags),
            })
    return out


def autocast(device):
    if str(device).startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------
def save_checkpoint(model, tokenizer, out_dir, settings):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(out_dir / "encoder")
    tokenizer.save_pretrained(out_dir / "encoder")
    torch.save({"slot_head": model.slot_head.state_dict(), "tag_head": model.tag_head.state_dict()},
               out_dir / "heads.pt")
    meta = {**settings, "slots": [list(s) for s in SLOTS], "tags": TAGS}
    (out_dir / "reader_config.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


class Reader:
    """A trained reader, ready to read messages."""

    def __init__(self, model, tokenizer, max_length, device):
        self.model, self.tokenizer = model, tokenizer
        self.max_length, self.device = max_length, device

    @classmethod
    def load(cls, ckpt_dir, device=None):
        ckpt_dir = Path(ckpt_dir)
        meta = json.loads((ckpt_dir / "reader_config.json").read_text(encoding="utf-8"))
        if [tuple(s) for s in meta["slots"]] != SLOTS or meta["tags"] != TAGS:
            raise ValueError("This checkpoint was trained on a different label schema.")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = ReaderModel(str(ckpt_dir / "encoder"), dropout=meta.get("dropout", 0.1))
        heads = torch.load(ckpt_dir / "heads.pt", map_location="cpu")
        model.slot_head.load_state_dict(heads["slot_head"])
        model.tag_head.load_state_dict(heads["tag_head"])
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir / "encoder"))
        return cls(model.to(device).eval(), tokenizer, meta.get("max_length", 192), device)

    def read_many(self, items):
        """items: list of (message, task). Returns a list of preference lists."""
        examples = [{"task": t, "text": m} for m, t in items]
        preds = predict(self.model, self.tokenizer, examples, self.max_length, device=self.device)
        results = []
        for (_, task), p in zip(items, preds):
            prefs = decode_slots(p["slots"], task)
            conf = {(SLOTS[i]): p["confidence"][i] for i, k in enumerate(p["slots"]) if k}
            for pref in prefs:
                pref["confidence"] = round(conf[(pref["concept"], pref["scope"], pref["duration"])], 4)
            results.append(prefs)
        return results

    def read(self, message, task):
        return self.read_many([(message, task)])[0]
