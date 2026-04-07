import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import NUM_LEADS, ECG_EMBED_DIM


class ResidualBlock1D(nn.Module):
    """
    One residual block for 1D signals.
    Input shape : (batch, channels, time)
    Output shape: (batch, out_channels, time // stride)
    """

    def __init__(self, in_channels, out_channels, kernel_size=7, stride=2, dropout=0.2):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=False
        )
        self.bn1   = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            bias=False
        )
        self.bn2     = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

        # Shortcut connection — matches dimensions if they change
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)   # residual addition
        out = F.relu(out)
        return out


class LeadAttention(nn.Module):
    """
    Novel Element 3 — Lead-selective attention.

    Learns to weight each of the 12 ECG leads differently
    depending on what's clinically relevant in the signal.
    For example: inferior MI → leads II, III, aVF matter most.

    Input : (batch, 12, time)
    Output: (batch, 12, time) — leads re-weighted
    """

    def __init__(self, num_leads=NUM_LEADS):
        super().__init__()
        # Small network that looks at the mean of each lead
        # and outputs a weight (0–1) per lead
        self.attention = nn.Sequential(
            nn.Linear(num_leads, num_leads * 2),
            nn.ReLU(),
            nn.Linear(num_leads * 2, num_leads),
            nn.Sigmoid()                           # weights between 0 and 1
        )

    def forward(self, x):
        # x shape: (batch, 12, time)
        # Compute mean amplitude per lead as a summary
        lead_means  = x.mean(dim=2)                # (batch, 12)
        lead_weights = self.attention(lead_means)   # (batch, 12)

        # Expand weights to multiply across time dimension
        lead_weights = lead_weights.unsqueeze(2)    # (batch, 12, 1)
        return x * lead_weights                     # (batch, 12, time)


class ECGEncoder(nn.Module):
    """
    Full ECG encoder pipeline:
      1. LeadAttention  — weight the 12 leads selectively
      2. ResidualBlocks — extract temporal features from signal
      3. Global pooling — collapse time dimension
      4. Projection     — output a 512-dim embedding vector

    Input : (batch, 1000, 12)  — raw signal from data loader
    Output: (batch, 512)       — embedding vector, L2-normalised
    """

    def __init__(self, embed_dim=ECG_EMBED_DIM, num_leads=NUM_LEADS):
        super().__init__()

        # Step 1: lead attention (novel element 3)
        self.lead_attention = LeadAttention(num_leads)

        # Step 2: initial convolution to expand channels
        self.input_conv = nn.Sequential(
            nn.Conv1d(num_leads, 64, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )

        # Step 3: stacked residual blocks
        # Each block roughly halves the time dimension
        self.res_blocks = nn.Sequential(
            ResidualBlock1D(64,  128, kernel_size=7, stride=2),
            ResidualBlock1D(128, 256, kernel_size=5, stride=2),
            ResidualBlock1D(256, 512, kernel_size=5, stride=2),
            ResidualBlock1D(512, 512, kernel_size=3, stride=2),
        )

        # Step 4: global average pooling collapses the time dimension
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Step 5: project to final embedding size
        self.projection = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, embed_dim)
        )

    def forward(self, x):
        # x arrives as (batch, 1000, 12) from data loader
        # Conv1d expects (batch, channels, time) — so transpose
        x = x.transpose(1, 2)              # → (batch, 12, 1000)

        # Apply lead-selective attention
        x = self.lead_attention(x)          # → (batch, 12, 1000)

        # Initial convolution
        x = self.input_conv(x)              # → (batch, 64, 500)

        # Residual blocks
        x = self.res_blocks(x)              # → (batch, 512, ~31)

        # Global average pool
        x = self.global_pool(x)             # → (batch, 512, 1)
        x = x.squeeze(2)                    # → (batch, 512)

        # Project to embedding space
        x = self.projection(x)              # → (batch, 512)

        # L2 normalise — essential for cosine similarity to work correctly
        x = F.normalize(x, p=2, dim=1)     # → (batch, 512), unit vectors

        return x


def get_ecg_encoder():
    """Returns a fresh ECGEncoder instance."""
    return ECGEncoder(embed_dim=ECG_EMBED_DIM, num_leads=NUM_LEADS)


if __name__ == "__main__":
    import numpy as np

    print("Testing ECG Encoder...")
    print("=" * 45)

    model = get_ecg_encoder()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters    : {total_params:,}")
    print(f"Trainable parameters: {trainable:,}")

    # Simulate a batch of 4 ECG signals (as your data loader produces)
    dummy_batch = torch.randn(4, 1000, 12)   # batch=4, time=1000, leads=12
    print(f"\nInput shape  : {dummy_batch.shape}")

    model.eval()
    with torch.no_grad():
        embeddings = model(dummy_batch)

    print(f"Output shape : {embeddings.shape}")    # should be (4, 512)

    # Verify L2 normalisation — each vector's norm should be exactly 1.0
    norms = embeddings.norm(dim=1)
    print(f"Embedding norms (should all be 1.0): {norms}")

    # Verify lead attention is working — print the weights for one sample
    model.eval()
    with torch.no_grad():
        x = dummy_batch[:1].transpose(1, 2)      # (1, 12, 1000)
        lead_means   = x.mean(dim=2)             # (1, 12)
        lead_weights = model.lead_attention.attention(lead_means)
        print(f"\nLead attention weights (12 leads):")
        lead_names = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
        for name, w in zip(lead_names, lead_weights[0].tolist()):
            bar = "█" * int(w * 20)
            print(f"  {name:4s}: {w:.4f}  {bar}")

    print("\nECG Encoder working correctly!")