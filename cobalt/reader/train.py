"""
train.py - fine-tunes the preference reader.

Trains on the train split, scores the validation split after every epoch, and keeps
the checkpoint with the best validation score (F1 on whole preferences: concept,
value, scope and duration all right). The test split is never touched here.

Run from the repository root:
    python -m cobalt.reader.train --seed 0
    python -m cobalt.reader.train --seed 0 --limit 300 --epochs 1      # quick check

Writes:
    checkpoints/reader/<run>/          the best model (encoder, heads, settings)
    outputs/reader/<run>/log.jsonl     one line per epoch: losses and validation scores
    outputs/reader/<run>/val_scores.json   validation scores of the kept checkpoint
<run> defaults to <encoder short name>_seed<seed>.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from cobalt.reader.data import decode_slots, load_split
from cobalt.reader.metrics import all_scores
from cobalt.reader.model import ReaderModel, autocast, collate, loss_fn, predict, save_checkpoint
from cobalt.schema import REPO


def set_seed(seed):
    """Seeds every random source, so a seed gives the same head initialization
    and shuffling order (GPU kernels can still vary very slightly).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gold_prefs(e):
    """The correct preference list of an example, rebuilt from its slot targets."""
    return decode_slots(e["slots"], e["task"])


def evaluate(model, tokenizer, examples, max_length, device):
    """All reader scores (metrics.all_scores) for a list of examples."""
    preds = predict(model, tokenizer, examples, max_length, device=device)
    pred_lists = [decode_slots(p["slots"], e["task"]) for p, e in zip(preds, examples)]
    return all_scores(examples, [gold_prefs(e) for e in examples], pred_lists,
                      [p["evidence"] for p in preds])


def main():
    """Parses the options, trains, scores val after every epoch, keeps the best."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="microsoft/deberta-v3-base")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5, help="learning rate for the encoder")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="learning rate for the new heads")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1, help="share of steps spent warming up")
    ap.add_argument("--max-length", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--tag-weight", type=float, default=2.0, help="weight of the evidence-tagging loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N train/val messages (for quick checks)")
    ap.add_argument("--run", default="", help="run name (default <encoder>_seed<seed>)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    set_seed(args.seed)
    run = args.run or f"{Path(args.encoder).name}_seed{args.seed}"
    ckpt_dir = REPO / "checkpoints" / "reader" / run
    log_dir = REPO / "outputs" / "reader" / run
    log_dir.mkdir(parents=True, exist_ok=True)

    train = load_split("train")
    val = load_split("val")
    if args.limit:
        train, val = train[:args.limit], val[:args.limit]
    print(f"run {run}: {len(train)} train / {len(val)} val messages on {args.device}")

    tokenizer = AutoTokenizer.from_pretrained(args.encoder, use_fast=True)
    model = ReaderModel(args.encoder, dropout=args.dropout).to(args.device)

    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate(tokenizer, b, args.max_length)[0],
                        generator=torch.Generator().manual_seed(args.seed))
    # Two learning rates: the pretrained encoder only needs small adjustments (3e-5),
    # while the heads start from random weights and need to move fast (1e-3).
    optimizer = torch.optim.AdamW([
        {"params": model.encoder_parameters(), "lr": args.lr},
        {"params": model.head_parameters(), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    total = args.epochs * len(loader)
    # Learning rate rises from 0 over the first 10% of steps (warmup keeps the random
    # heads from pushing large updates into the encoder early), then falls linearly to 0
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total), total)

    settings = {k: v for k, v in vars(args).items() if k not in ("device", "run")}
    best, best_epoch = -1.0, 0
    log = open(log_dir / "log.jsonl", "w", encoding="utf-8")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, sums, n = time.time(), [0.0, 0.0, 0.0], 0
        for batch in tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            batch = {k: v.to(args.device) for k, v in batch.items()}
            slot_t, tag_t = batch.pop("slot_targets"), batch.pop("tag_targets")
            with autocast(args.device):
                slot_logits, tag_logits = model(**batch)
            loss, slot_loss, tag_loss = loss_fn(slot_logits, tag_logits, slot_t, tag_t, args.tag_weight)
            if not torch.isfinite(loss):
                raise SystemExit(f"Loss became {loss.item()} in epoch {epoch}, step {n + 1}. "
                                 "Stopping: the model is no longer learning.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # guards against spikes
            optimizer.step()
            scheduler.step()
            for i, v in enumerate((loss.item(), slot_loss.item(), tag_loss.item())):
                sums[i] += v
            n += 1

        # Model selection on val only: the checkpoint kept is the epoch with the best
        # whole-preference F1 (concept, value, scope and duration all right)
        scores = evaluate(model, tokenizer, val, args.max_length, args.device)
        f1 = scores["preferences"]["full"]["f1"]
        row = {"epoch": epoch, "seconds": round(time.time() - t0, 1),
               "loss": round(sums[0] / n, 4), "slot_loss": round(sums[1] / n, 4),
               "tag_loss": round(sums[2] / n, 4), "val": scores}
        log.write(json.dumps(row) + "\n")
        log.flush()
        kept = ""
        if f1 > best:
            best, best_epoch = f1, epoch
            save_checkpoint(model, tokenizer, ckpt_dir, settings)
            (log_dir / "val_scores.json").write_text(json.dumps({"epoch": epoch, **scores}, indent=1))
            kept = "  (kept)"
        print(f"epoch {epoch}: loss {row['loss']:.4f} | val preference F1 {f1:.4f}, "
              f"exact match {scores['exact_match']:.4f}, evidence F1 {scores['evidence_f1']['overall']:.4f}"
              f" | {row['seconds']}s{kept}")
    log.close()
    print(f"\nBest validation preference F1 {best:.4f} at epoch {best_epoch}")
    print(f"Checkpoint: {ckpt_dir}")
    print(f"Scores:     {log_dir / 'val_scores.json'}")


if __name__ == "__main__":
    main()
