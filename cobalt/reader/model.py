import torch
import torch.nn as nn

from transformers import AutoModel

from cobalt.reader.dataset import NUM_LABELS, ENCODER


class PreferenceReader(nn.Module):

    def __init__(
        self,
        encoder_name=ENCODER,
        num_labels=NUM_LABELS,
        hidden_dim=256,
        dropout=0.1,
        sep_token_id=None
    ):

        super().__init__()

        self.num_labels = num_labels
        self.sep_token_id = sep_token_id

        # Pretrained MiniLM encoder
        self.encoder = AutoModel.from_pretrained(
            encoder_name
        )

        encoder_dim = self.encoder.config.hidden_size

        # Preference classification head
        self.classifier = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels)
        )

        # Evidence extraction head
        # 3 evidence types and 2 endpoints per label
        self.evidence_head = nn.Linear(
            encoder_dim,
            num_labels * 3 * 2
        )

    def mean_pooling(self, hidden_states, attention_mask):

        # Ignore padding tokens
        mask = attention_mask.unsqueeze(-1).float()

        summed = torch.sum(
            hidden_states * mask,
            dim=1
        )

        counts = torch.clamp(
            mask.sum(dim=1),
            min=1e-9
        )

        return summed / counts

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids
    ):

        # Encode user message and task context
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        hidden_states = outputs.last_hidden_state

        # Mean pooling for message classification
        pooled = self.mean_pooling(
            hidden_states,
            attention_mask
        )

        # Predict preference combinations
        preference_logits = self.classifier(pooled)

        # Predict evidence start and end positions
        evidence_logits = self.evidence_head(
            hidden_states
        )

        batch_size, seq_length, _ = hidden_states.shape

        evidence_logits = evidence_logits.reshape(
            batch_size,
            seq_length,
            self.num_labels,
            3,
            2
        )

        evidence_logits = evidence_logits.permute(
            0, 2, 3, 4, 1
        )

        # Restrict evidence to the user message and CLS
        evidence_mask = (
            attention_mask.bool()
            & (token_type_ids == 0)
        )

        if self.sep_token_id is not None:
            evidence_mask = (
                evidence_mask
                & (input_ids != self.sep_token_id)
            )

        evidence_logits = evidence_logits.masked_fill(
            ~evidence_mask[:, None, None, None, :],
            torch.finfo(evidence_logits.dtype).min
        )

        return {
            "preference_logits": preference_logits,
            "evidence_logits": evidence_logits
        }


# Model test
if __name__ == "__main__":

    from transformers import AutoTokenizer

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER
    )

    model = PreferenceReader(
        sep_token_id=tokenizer.sep_token_id
    ).to(device)

    model.eval()

    encoding = tokenizer(
        [
            "From now on, keep my emails professional.",
            "What is gradient descent?"
        ],
        text_pair=[
            "email",
            "tutoring"
        ],
        max_length=256,
        padding="max_length",
        truncation="only_first",
        return_tensors="pt"
    )

    encoding = {
        key: value.to(device)
        for key, value in encoding.items()
    }

    with torch.inference_mode():
        outputs = model(
            encoding["input_ids"],
            encoding["attention_mask"],
            encoding["token_type_ids"]
        )

    print("Device:", device)

    print(
        "Preference logits:",
        outputs["preference_logits"].shape
    )

    print(
        "Evidence logits:",
        outputs["evidence_logits"].shape
    )

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    print("\nModel test complete.")
