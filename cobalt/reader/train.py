import json
import random

import numpy as np
import torch

from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)
from tqdm import tqdm

from cobalt.reader.dataset import (
    PreferenceDataset,
    DATA_DIR,
    ROOT,
    ENCODER,
    LABELS
)

from cobalt.reader.model import PreferenceReader
from cobalt.reader.loss import COBALTLoss


# ----------------------------------------
# Hyperparameters
# ----------------------------------------

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
MAX_LENGTH = 256
HIDDEN_DIM = 256
DROPOUT = 0.1
POSITIVE_WEIGHT = 10.0
EVIDENCE_WEIGHT = 0.25
GRAD_CLIP = 1.0
SEED = 0
CLASSIFIER_LR = 1e-3
EVIDENCE_LR = 1e-4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ----------------------------------------
# Reproducibility
# ----------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------
# Training function
# ----------------------------------------

def train_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0
    total_pref_loss = 0.0
    total_evidence_loss = 0.0

    progress = tqdm(
        loader,
        desc="Training"
    )

    for batch in progress:

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        # Reset gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["token_type_ids"]
        )

        # Calculate combined loss
        losses = criterion(
            outputs,
            batch["labels"],
            batch["valid_mask"],
            batch["evidence"]
        )

        loss = losses["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        # Backpropagation
        loss.backward()

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP,
            error_if_nonfinite=True
        )

        # Update model parameters
        optimizer.step()

        total_loss += loss.item()

        total_pref_loss += (
            losses["preference_loss"].item()
        )

        total_evidence_loss += (
            losses["evidence_loss"].item()
        )

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return {
        "loss": total_loss / len(loader),
        "preference_loss": total_pref_loss / len(loader),
        "evidence_loss": total_evidence_loss / len(loader)
    }


# ----------------------------------------
# Validation function
# ----------------------------------------

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_pref_loss = 0.0
    total_evidence_loss = 0.0

    all_probs = []
    all_labels = []
    all_masks = []

    evidence_correct = 0
    evidence_total = 0

    with torch.inference_mode():

        for batch in tqdm(
            loader,
            desc="Validation"
        ):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            outputs = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch["token_type_ids"]
            )

            losses = criterion(
                outputs,
                batch["labels"],
                batch["valid_mask"],
                batch["evidence"]
            )

            total_loss += losses["loss"].item()

            total_pref_loss += (
                losses["preference_loss"].item()
            )

            total_evidence_loss += (
                losses["evidence_loss"].item()
            )

            # Convert preference logits to probabilities
            probabilities = torch.sigmoid(
                outputs["preference_logits"]
            )

            all_probs.append(probabilities.cpu())
            all_labels.append(batch["labels"].cpu())
            all_masks.append(batch["valid_mask"].cpu())

            # Evaluate evidence endpoints
            evidence_mask = (
                (batch["evidence"] != -100)
                & (batch["labels"] == 1)[:, :, None, None]
                & batch["valid_mask"][:, :, None, None]
            )

            if evidence_mask.any():

                predictions = outputs["evidence_logits"][
                    evidence_mask
                ].argmax(dim=-1)

                targets = batch["evidence"][
                    evidence_mask
                ]

                evidence_correct += (
                    predictions == targets
                ).sum().item()

                evidence_total += targets.numel()

    probabilities = torch.cat(all_probs)
    labels = torch.cat(all_labels).bool()
    masks = torch.cat(all_masks)

    # Select classification threshold using validation
    best_f1 = -1.0
    best_metrics = {}

    for threshold in [
        0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
    ]:

        predictions = probabilities >= threshold

        # Prevent predictions for invalid preferences
        predictions = predictions & masks

        y_true = labels[masks].numpy()
        y_pred = predictions[masks].numpy()

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        exact_match = (
            predictions == labels
        ).all(dim=1).float().mean().item()

        if f1 > best_f1:

            best_f1 = f1

            best_metrics = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "exact_match": exact_match,
                "threshold": threshold
            }

    best_metrics.update({

        "loss": total_loss / len(loader),

        "preference_loss":
            total_pref_loss / len(loader),

        "evidence_loss":
            total_evidence_loss / len(loader),

        "evidence_accuracy":
            evidence_correct / max(evidence_total, 1)

    })

    return best_metrics


# ----------------------------------------
# Main training program
# ----------------------------------------

def main():

    set_seed(SEED)

    print("Device:", DEVICE)

    # Create output directories
    checkpoint_dir = ROOT / "checkpoints"
    output_dir = ROOT / "outputs"

    checkpoint_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER,
        use_fast=True
    )

    # Load datasets
    train_dataset = PreferenceDataset(
        DATA_DIR / "train.jsonl",
        tokenizer,
        max_length=MAX_LENGTH
    )

    val_dataset = PreferenceDataset(
        DATA_DIR / "val.jsonl",
        tokenizer,
        max_length=MAX_LENGTH
    )

    # Initialize DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Initialize model
    model = PreferenceReader(
        encoder_name=ENCODER,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
        sep_token_id=tokenizer.sep_token_id
    ).to(DEVICE)

    # Initialize objective function
    criterion = COBALTLoss(
        evidence_weight=EVIDENCE_WEIGHT,
        positive_weight=POSITIVE_WEIGHT
    ).to(DEVICE)

    # Initialize optimizer
    optimizer = AdamW(
        [
            {
                "params": model.encoder.parameters(),
                "lr": LEARNING_RATE
            },
            {
                "params": model.classifier.parameters(),
                "lr": CLASSIFIER_LR
            },
            {
                "params": model.evidence_head.parameters(),
                "lr": EVIDENCE_LR
            }
        ],
        weight_decay = WEIGHT_DECAY
    )

    best_f1 = -1.0
    history = []

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Training batches:", len(train_loader))

    # Training loop
    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_metrics = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_metrics = validate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Training Loss: "
            f"{train_metrics['loss']:.4f}"
        )

        print(
            f"Validation Loss: "
            f"{val_metrics['loss']:.4f}"
        )

        print(
            f"Precision: "
            f"{val_metrics['precision']:.4f}"
        )

        print(
            f"Recall: "
            f"{val_metrics['recall']:.4f}"
        )

        print(
            f"F1 Score: "
            f"{val_metrics['f1']:.4f}"
        )

        print(
            f"Exact Match: "
            f"{val_metrics['exact_match']:.4f}"
        )

        print(
            f"Evidence Accuracy: "
            f"{val_metrics['evidence_accuracy']:.4f}"
        )

        print(
            f"Best Threshold: "
            f"{val_metrics['threshold']:.2f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train": train_metrics,
            "validation": val_metrics
        })

        # Save training history after each epoch
        with open(
            output_dir / "reader_history.json",
            "w"
        ) as file:

            json.dump(history, file, indent=4)

        # Save best-performing model
        if val_metrics["f1"] > best_f1:

            best_f1 = val_metrics["f1"]

            torch.save({

                "epoch": epoch + 1,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "validation_metrics":
                    val_metrics,

                "threshold":
                    val_metrics["threshold"],

                "labels": LABELS,

                "config": {
                    "encoder": ENCODER,
                    "hidden_dim": HIDDEN_DIM,
                    "dropout": DROPOUT,
                    "max_length": MAX_LENGTH,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "positive_weight": POSITIVE_WEIGHT,
                    "evidence_weight": EVIDENCE_WEIGHT,
                    "seed": SEED,
                    "classifier_lr": CLASSIFIER_LR,
                    "evidence_lr": EVIDENCE_LR
                }

            }, checkpoint_dir / "best_reader.pt")

            print("Best model saved.")

    print("\nTraining complete.")
    print(f"Best validation F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
