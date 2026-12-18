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
    """The first half of the tokenizer pair. The task tells the reader what
    "the current task" is for preferences with no scope words (rule 4).
    """
    return f"task: {task}"


class ReaderModel(nn.Module):
    """Encoder plus two heads: one class per slot (the bottleneck) and one
    evidence tag per token. Returns logits; the loss and decoding live elsewhere.
    """
    def __init__(self, encoder_name, dropout=0.1):
        super().__init__()
        # Always train in 32-bit. Some checkpoints (DeBERTa-v3 included) are stored in
        # 16-bit, and recent transformers versions keep that precision on load; training
        # 16-bit weights directly overflows and the loss becomes nan.
        self.encoder = AutoModel.from_pretrained(encoder_name, dtype=torch.float32)
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        # The slot head reads the first token AND the mean of all tokens: the first
        # token summarizes the pair, while the mean keeps evidence from anywhere in a
        # long message. One linear layer scores every class of every slot at once
        # (42 slots x 3 classes), so slots share the encoder but not their weights.
        self.slot_head = nn.Linear(2 * h, len(SLOTS) * MAX_CLASSES)
        self.tag_head = nn.Linear(h, len(TAGS))     # one of 9 evidence tags per token
        self.register_buffer("class_mask", CLASS_MASK.clone(), persistent=False)
        # DeBERTa-v3 has no segment embeddings (type_vocab_size 0); BERT-style encoders do
        self.uses_token_types = getattr(self.encoder.config, "type_vocab_size", 0) > 0

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """Returns (slot_logits: batch x slots x classes, tag_logits: batch x tokens x tags),
        both in float32 so the loss is computed at full precision under bfloat16 autocast.
        """
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if self.uses_token_types and token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        hidden = self.encoder(**kwargs).last_hidden_state            # B x T x h
        # Mean over real tokens only: padding is masked out of both sum and count
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        pooled = torch.cat([hidden[:, 0], mean], dim=-1)
        slot_logits = self.slot_head(self.dropout(pooled)).float()
        slot_logits = slot_logits.view(-1, len(SLOTS), MAX_CLASSES)
        # "other" slots have 2 classes, the rest 3; the unused third logit is set to a
        # large negative so softmax gives it ~0 probability and argmax never picks it
        slot_logits = slot_logits.masked_fill(~self.class_mask, -1e4)   # B x S x C
        tag_logits = self.tag_head(self.dropout(hidden)).float()      # B x T x tags
        return slot_logits, tag_logits

    def head_parameters(self):
        """The new, randomly initialized layers (trained with a higher learning rate)."""
        return list(self.slot_head.parameters()) + list(self.tag_head.parameters())

    def encoder_parameters(self):
        """The pretrained encoder (fine-tuned with a small learning rate)."""
        return list(self.encoder.parameters())


def loss_fn(slot_logits, tag_logits, slot_targets, tag_targets, tag_weight=1.0):
    """Training loss: slot cross-entropy plus tag_weight x evidence-tag cross-entropy.

    slot_logits: batch x 42 x 3, slot_targets: gold class per slot (0 = none)
    tag_logits:  batch x tokens x 9, tag_targets: gold tag per token (-100 = ignore)
    Returns (total, slot loss, tag loss); the last two are detached, for logging.
    """
    # Summed over the 42 slots, then averaged over the batch. Averaging over slots
    # made the ~1 filled slot per message count for almost nothing, and the model
    # learned to predict "none" everywhere; summing doubled preference F1 in testing.
    slot_loss = nn.functional.cross_entropy(
        slot_logits.reshape(-1, MAX_CLASSES), slot_targets.reshape(-1),
        reduction="sum") / slot_targets.shape[0]
    tag_loss = nn.functional.cross_entropy(
        tag_logits.reshape(-1, len(TAGS)), tag_targets.reshape(-1), ignore_index=-100)
    # tag_weight (default 2.0 in train.py) balances the two: after summing, the slot
    # loss is much larger than the per-token tag loss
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
    # Keep character offsets only for tokens of the message (sequence 1), so evidence
    # spans, which are positions in the message, line up with tokens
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
            # Rule 7: a one-off always applies to the current task, so one-off slots for
            # other tasks may only predict "none" (class 0)
            logits[~allowed_by_task[e["task"]], 1:] = -1e4
            probs = logits.softmax(-1)
            conf, labels = probs.max(-1)    # the chosen class and its probability per slot
            tags = tag_logits[i].argmax(-1).tolist()
            out.append({
                "slots": labels.tolist(),
                "confidence": conf.tolist(),
                "evidence": tags_to_spans(offsets[i], tags),
            })
    return out


def autocast(device):
    """bfloat16 mixed precision on GPUs that support it (faster, same range as
    float32, so no overflow); weights stay float32. Off on CPU.
    """
    if str(device).startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------
def save_checkpoint(model, tokenizer, out_dir, settings):
    """Saves the fine-tuned encoder and tokenizer (encoder/), the two heads (heads.pt)
    and the training settings plus the label schema (reader_config.json). The schema
    is checked on load, so a checkpoint can't be used with mismatched labels.
    """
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
        """Use Reader.load(checkpoint_dir) rather than building one directly."""
        self.model, self.tokenizer = model, tokenizer
        self.max_length, self.device = max_length, device

    @classmethod
    def load(cls, ckpt_dir, device=None):
        """Loads a checkpoint saved by save_checkpoint, on the GPU if there is one."""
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
        """One message: returns its preferences, each with a confidence."""
        return self.read_many([(message, task)])[0]
