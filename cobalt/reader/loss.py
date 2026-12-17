import torch
import torch.nn as nn
import torch.nn.functional as F


class COBALTLoss(nn.Module):

    def __init__(
        self,
        evidence_weight=1.0,
        positive_weight=10.0
    ):

        super().__init__()

        self.evidence_weight = evidence_weight

        # Preference classification loss
        self.preference_loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(positive_weight),
            reduction="none"
        )

    def forward(
        self,
        outputs,
        labels,
        valid_mask,
        evidence_targets
    ):

        preference_logits = outputs["preference_logits"]
        evidence_logits = outputs["evidence_logits"]

        # ----------------------------------------
        # Preference classification loss
        # ----------------------------------------

        pref_losses = self.preference_loss(
            preference_logits,
            labels
        )

        # Exclude invalid preference combinations
        pref_loss = pref_losses[valid_mask].mean()

        # ----------------------------------------
        # Evidence extraction loss
        # ----------------------------------------

        # Only supervise evidence for expressed,
        # valid preferences with available targets
        active_preferences = (
            (labels == 1) & valid_mask
        )

        evidence_mask = (
            (evidence_targets != -100)
            & active_preferences[:, :, None, None]
        )

        if evidence_mask.any():

            selected_logits = evidence_logits[
                evidence_mask
            ]

            selected_targets = evidence_targets[
                evidence_mask
            ]

            evidence_loss = F.cross_entropy(
                selected_logits,
                selected_targets
            )

        else:

            # Messages may contain no preferences
            evidence_loss = preference_logits.sum() * 0.0

        # ----------------------------------------
        # Combined objective function
        # ----------------------------------------

        total_loss = (
            pref_loss
            + self.evidence_weight * evidence_loss
        )

        return {
            "loss": total_loss,
            "preference_loss": pref_loss,
            "evidence_loss": evidence_loss
        }


# Test forward and backward passes
if __name__ == "__main__":

    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from cobalt.reader.dataset import (
        PreferenceDataset,
        DATA_DIR,
        ENCODER
    )

    from cobalt.reader.model import PreferenceReader

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER
    )

    dataset = PreferenceDataset(
        DATA_DIR / "train.jsonl",
        tokenizer
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False
    )

    model = PreferenceReader(
        sep_token_id=tokenizer.sep_token_id
    ).to(device)

    criterion = COBALTLoss().to(device)

    batch = next(iter(loader))

    batch = {
        key: value.to(device)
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

    print("Device:", device)

    for name, value in losses.items():
        print(f"{name}: {value.item():.4f}")

    assert torch.isfinite(losses["loss"])

    # Verify backpropagation
    losses["loss"].backward()

    print(
        "Encoder gradients:",
        any(
            p.grad is not None
            for p in model.encoder.parameters()
        )
    )

    print(
        "Classifier gradients:",
        any(
            p.grad is not None
            for p in model.classifier.parameters()
        )
    )

    print(
        "Evidence head gradients:",
        any(
            p.grad is not None
            for p in model.evidence_head.parameters()
        )
    )

    assert all(
        torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.grad is not None
    )

    print("All computed gradients are finite.")
    print("\nLoss function test complete.")
