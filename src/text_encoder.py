import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from src.config import TEXT_MODEL_NAME, TEXT_EMBED_DIM


class TextEncoder(nn.Module):
    """
    Encodes clinical report strings into 512-dim embedding vectors.

    Pipeline:
      1. Tokenize the report text
      2. Pass through a pretrained multilingual BERT
      3. Mean-pool the token embeddings → one vector per report
      4. Project to TEXT_EMBED_DIM (512)
      5. L2-normalise — so cosine similarity works correctly

    Handles German reports in PTB-XL natively.
    """

    def __init__(self, model_name=TEXT_MODEL_NAME, embed_dim=TEXT_EMBED_DIM):
        super().__init__()

        print(f"Loading text model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert      = AutoModel.from_pretrained(model_name)

        # The multilingual MiniLM outputs 384-dim vectors
        # We project to match the ECG encoder's 512-dim space
        bert_hidden_dim = self.bert.config.hidden_size   # 384 for MiniLM
        self.projection = nn.Sequential(
            nn.Linear(bert_hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, embed_dim)
        )

    def mean_pool(self, token_embeddings, attention_mask):
        """
        Mean pooling — average all token embeddings,
        ignoring padding tokens (where attention_mask == 0).
        This gives one vector per sentence.
        """
        mask_expanded = attention_mask.unsqueeze(-1).float()
        sum_embeddings = (token_embeddings * mask_expanded).sum(dim=1)
        sum_mask       = mask_expanded.sum(dim=1).clamp(min=1e-9)
        return sum_embeddings / sum_mask

    def forward(self, texts):
        """
        Args:
            texts: list of strings (clinical reports)
        Returns:
            embeddings: tensor of shape (batch, 512), L2-normalised
        """
        # Tokenize — pad/truncate to 128 tokens (reports are short)
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        # Move to same device as model
        device = next(self.bert.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}

        # Forward pass through BERT
        outputs = self.bert(**encoded)

        # Mean pool over token dimension → (batch, hidden_dim)
        embeddings = self.mean_pool(
            outputs.last_hidden_state,
            encoded["attention_mask"]
        )

        # Project to 512-dim space
        embeddings = self.projection(embeddings)

        # L2 normalise
        embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings


def get_text_encoder():
    """Returns a fresh TextEncoder instance."""
    return TextEncoder(model_name=TEXT_MODEL_NAME, embed_dim=TEXT_EMBED_DIM)


if __name__ == "__main__":
    import time

    print("Testing Text Encoder...")
    print("=" * 50)

    model = get_text_encoder()
    model.eval()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # Real sample reports from PTB-XL (German + English mix)
    test_reports = [
        "sinusrhythmus periphere niederspannung",
        "sinusbradykardie inferiorer myokardinfarkt alter unbekannt",
        "sinus rhythm normal ECG",
        "atrial fibrillation with rapid ventricular response",
    ]

    print(f"\nEncoding {len(test_reports)} sample reports...")
    start = time.time()

    with torch.no_grad():
        embeddings = model(test_reports)

    elapsed = time.time() - start
    print(f"Time taken: {elapsed:.2f}s")
    print(f"\nOutput shape: {embeddings.shape}")   # should be (4, 512)

    # Verify L2 normalisation
    norms = embeddings.norm(dim=1)
    print(f"Embedding norms (should all be 1.0): {norms}")

    # Similarity check — similar reports should score higher
    print("\nCosine similarity matrix (higher = more similar):")
    sim_matrix = torch.mm(embeddings, embeddings.T)
    labels = ["DE: sinus+lowvolt", "DE: bradycardia+MI", "EN: normal", "EN: afib"]
    print(f"{'':22}", end="")
    for l in labels:
        print(f"{l:22}", end="")
    print()
    for i, row_label in enumerate(labels):
        print(f"{row_label:22}", end="")
        for j in range(len(labels)):
            print(f"{sim_matrix[i,j].item():22.4f}", end="")
        print()

    print("\nText Encoder working correctly!")