import json

import torch

from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm

from cobalt.reader.dataset import (
    PreferenceDataset,
    DATA_DIR,
    ROOT,
    LABELS
)

from cobalt.reader.model import PreferenceReader


# ----------------------------------------
# Configuration
# ----------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = ROOT / "checkpoints" / "best_reader.pt"
TEST_PATH = DATA_DIR / "test.jsonl"
OUTPUT_PATH = ROOT / "outputs" / "reader_test_results.json"


# ----------------------------------------
# Classification metrics
# ----------------------------------------

def calculate_metrics(labels, predictions, masks):

    y_true = labels[masks].numpy()
    y_pred = predictions[masks].numpy()

    return {
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),

        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),

        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),

        "exact_match": (
            predictions == labels
        ).all(dim=1).float().mean().item(),

        "support": int(y_true.sum())
    }


# ----------------------------------------
# Metrics by concept, scope, or duration
# ----------------------------------------

def grouped_metrics(labels, predictions, masks, position):

    groups = sorted({
        label[position] for label in LABELS
    })

    results = {}

    for group in groups:

        indices = [
            i for i, label in enumerate(LABELS)
            if label[position] == group
        ]

        results[group] = calculate_metrics(
            labels[:, indices],
            predictions[:, indices],
            masks[:, indices]
        )

    return results


# ----------------------------------------
# Evaluation
# ----------------------------------------

def evaluate(model, loader, threshold):

    model.eval()

    all_labels = []
    all_predictions = []
    all_masks = []

    evidence_correct = 0
    evidence_total = 0

    with torch.inference_mode():

        for batch in tqdm(loader, desc="Testing"):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            # Forward pass
            outputs = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch["token_type_ids"]
            )

            # Convert logits into probabilities
            probabilities = torch.sigmoid(
                outputs["preference_logits"]
            )

            # Apply the threshold selected during validation
            masks = batch["valid_mask"].bool()

            predictions = (
                probabilities >= threshold
            ) & masks

            labels = batch["labels"].bool()

            all_labels.append(labels.cpu())
            all_predictions.append(predictions.cpu())
            all_masks.append(masks.cpu())

            # Evaluate evidence endpoints
            evidence_mask = (
                (batch["evidence"] != -100)
                & labels[:, :, None, None]
                & masks[:, :, None, None]
            )

            if evidence_mask.any():

                evidence_predictions = (
                    outputs["evidence_logits"][evidence_mask]
                    .argmax(dim=-1)
                )

                targets = batch["evidence"][evidence_mask]

                evidence_correct += (
                    evidence_predictions == targets
                ).sum().item()

                evidence_total += targets.numel()

    labels = torch.cat(all_labels)
    predictions = torch.cat(all_predictions)
    masks = torch.cat(all_masks)

    results = calculate_metrics(
        labels, predictions, masks
    )

    results["evidence_accuracy"] = (
        evidence_correct / evidence_total
        if evidence_total else None
    )

    results["by_concept"] = grouped_metrics(
        labels, predictions, masks, position=0
    )

    results["by_scope"] = grouped_metrics(
        labels, predictions, masks, position=2
    )

    results["by_duration"] = grouped_metrics(
        labels, predictions, masks, position=3
    )

    return results


# ----------------------------------------
# Main evaluation program
# ----------------------------------------

def main():

    print("Device:", DEVICE)

    # Load our locally trained checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    config = checkpoint["config"]
    threshold = checkpoint["threshold"]

    # Verify label ordering
    if [tuple(x) for x in checkpoint["labels"]] != [
        tuple(x) for x in LABELS
    ]:
        raise ValueError("Checkpoint labels do not match dataset labels.")

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Classification threshold:", threshold)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config["encoder"],
        use_fast=True
    )

    # Load unseen test dataset
    test_dataset = PreferenceDataset(
        TEST_PATH,
        tokenizer,
        max_length=config["max_length"]
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False
    )

    print("Test samples:", len(test_dataset))

    # Reconstruct model architecture
    model = PreferenceReader(
        encoder_name=config["encoder"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        sep_token_id=tokenizer.sep_token_id
    ).to(DEVICE)

    # Restore trained weights
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Evaluate
    results = evaluate(
        model,
        test_loader,
        threshold
    )

    results["checkpoint_epoch"] = checkpoint["epoch"]
    results["threshold"] = threshold
    results["test_samples"] = len(test_dataset)

    # Save evaluation results
    OUTPUT_PATH.parent.mkdir(exist_ok=True)

    with open(OUTPUT_PATH, "w") as file:
        json.dump(results, file, indent=4)

    # Display overall results
    print("\n=== Overall Test Results ===")

    for metric in [
        "precision",
        "recall",
        "f1",
        "exact_match",
        "evidence_accuracy"
    ]:
        value = results[metric]
        print(
            f"{metric}: {value:.4f}"
            if value is not None
            else f"{metric}: N/A"
        )

    # Display grouped results
    for category in [
        "by_concept",
        "by_scope",
        "by_duration"
    ]:

        print(f"\n=== {category.replace('_', ' ').title()} ===")

        for name, metrics in results[category].items():

            print(
                f"{name:20s} "
                f"Precision: {metrics['precision']:.4f} "
                f"Recall: {metrics['recall']:.4f} "
                f"F1: {metrics['f1']:.4f}"
            )

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
