"""
models_payload.py — PyTorch Neural Networks for Packet Payload (S1, S3, S4)
===========================================================================
Every model follows the exact same simple pattern:
  1. `extract_embeddings(x)` -> turns a payload into a compact feature vector (16 or 32 dims)
  2. `forward(x)`            -> passes that embedding into a Linear layer to predict class logits

Included models:
  - Payload1DCNN                (S1-A/B: 1D raw byte sequences)
  - Payload2DCNN                (S1-C:   2D spatial grayscale images)
  - ByteStackConcatCNN          (S1-D1:  16x16 byte-frequency image CNN from ByteStack-ID [3])
  - PayloadCNNLSTM              (S3:     1D-CNN + LSTM sequence baseline)
  - ByteStackIntegratedStacking (S4-P2:  Frozen One-vs-All CNNs + Dense meta-learner)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _HeaderBranch(nn.Module):
    """Small network for optional packet header features [sttl, total_len, protocol_m] (S1-E1)."""

    def __init__(self, header_dim=3, out_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(header_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, headers):
        return self.net(headers)


class Payload1DCNN(nn.Module):
    """3-block 1D-CNN for raw byte sequences of shape (batch, 1, N)."""

    def __init__(self, num_classes=12, embed_dim=32, use_headers=False, header_dim=3, dropout=0.2):
        super().__init__()
        self.use_headers = use_headers
        self.embed_dim = embed_dim

        # 3 Conv1d blocks that scan byte patterns along the packet
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),  # Always outputs shape (batch, 128, 1)
        )

        self.header_branch = _HeaderBranch(header_dim, 16) if use_headers else None
        dense_input_size = 128 + (16 if use_headers else 0)

        self.embedding_head = nn.Sequential(
            nn.Linear(dense_input_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def extract_embeddings(self, x, headers=None):
        features = self.conv_layers(x).flatten(1)
        if self.use_headers:
            features = torch.cat([features, self.header_branch(headers)], dim=1)
        return self.embedding_head(features)

    def forward(self, x, headers=None):
        return self.classifier(self.extract_embeddings(x, headers=headers))


class Payload2DCNN(nn.Module):
    """3-block 2D-CNN for spatial grayscale payload images of shape (batch, 1, H, W)."""

    def __init__(self, num_classes=12, embed_dim=32, use_headers=False, header_dim=3, dropout=0.2):
        super().__init__()
        self.use_headers = use_headers
        self.embed_dim = embed_dim

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # Always outputs shape (batch, 128, 1, 1)
        )

        self.header_branch = _HeaderBranch(header_dim, 16) if use_headers else None
        dense_input_size = 128 + (16 if use_headers else 0)

        self.embedding_head = nn.Sequential(
            nn.Linear(dense_input_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def extract_embeddings(self, x, headers=None):
        features = self.conv_layers(x).flatten(1)
        if self.use_headers:
            features = torch.cat([features, self.header_branch(headers)], dim=1)
        return self.embedding_head(features)

    def forward(self, x, headers=None):
        return self.classifier(self.extract_embeddings(x, headers=headers))


class ByteStackConcatCNN(nn.Module):
    """Deep Concatenated 2D-CNN for 16x16 Byte-Frequency Images (ByteStack-ID [3]).

    Uses 4 conv blocks (8 -> 16 -> 32 filters) with skip concatenations so the model
    combines both fine pixel details and higher-level patterns, ending in a 16-dim embedding.
    """

    def __init__(self, num_classes=12, use_headers=False, header_dim=3, dropout=0.2):
        super().__init__()
        self.use_headers = use_headers
        self.embed_dim = 16

        # Block 1: (1, 16, 16) -> (8, 8, 8)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        # Block 2: (8, 8, 8) -> (16, 8, 8)
        self.block2 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        # Block 3 takes concat(block1, block2) = 8+16 = 24 channels -> (32, 4, 4)
        self.block3 = nn.Sequential(
            nn.Conv2d(24, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        # Block 4: (32, 4, 4) -> (32, 4, 4)
        self.block4 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.skip_pool = nn.MaxPool2d(2)

        # Concat(block4 [32 ch], pooled skip [24 ch]) = 56 channels of 4x4 = 896 numbers
        flat_size = (32 + 24) * 4 * 4
        self.header_branch = _HeaderBranch(header_dim, 16) if use_headers else None
        dense_input_size = flat_size + (16 if use_headers else 0)

        self.dense_stack = nn.Sequential(
            nn.Linear(dense_input_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 16),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(16, num_classes)

    def extract_embeddings(self, x, headers=None):
        out1 = self.block1(x)
        out2 = self.block2(out1)
        skip_12 = torch.cat([out1, out2], dim=1)       # (batch, 24, 8, 8)

        out3 = self.block3(skip_12)                    # (batch, 32, 4, 4)
        out4 = self.block4(out3)                       # (batch, 32, 4, 4)
        combined = torch.cat([out4, self.skip_pool(skip_12)], dim=1).flatten(1)

        if self.use_headers:
            combined = torch.cat([combined, self.header_branch(headers)], dim=1)
        return self.dense_stack(combined)

    def forward(self, x, headers=None):
        return self.classifier(self.extract_embeddings(x, headers=headers))


class PayloadCNNLSTM(nn.Module):
    """1D-CNN + LSTM hybrid model for Scenario S3 Payload benchmark."""

    def __init__(self, num_classes=12, lstm_hidden=64, embed_dim=32, dropout=0.2):
        super().__init__()
        self.embed_dim = embed_dim

        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(input_size=64, hidden_size=lstm_hidden, batch_first=True)
        self.embedding_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def extract_embeddings(self, x):
        # Conv1d outputs (batch, channels, length) -> transpose to (batch, length, channels) for LSTM
        seq_features = self.conv(x).transpose(1, 2)
        _, (last_hidden, _) = self.lstm(seq_features)
        return self.embedding_head(last_hidden[-1])

    def forward(self, x):
        return self.classifier(self.extract_embeddings(x))


class ByteStackIntegratedStacking(nn.Module):
    """Scenario S4-P2: Combines frozen One-vs-All ByteStack CNNs into a Dense Meta-Learner.

    How it works:
      1. Train one binary ByteStackConcatCNN per attack class on D1.
      2. Freeze all base CNNs so their weights do NOT change.
      3. Concatenate each base CNN's 16-number embedding and train the Dense meta-learner on D2.
    """

    def __init__(self, ova_base_learners, num_classes=12, dropout=0.25):
        super().__init__()
        if not ova_base_learners:
            raise ValueError("Pass at least one trained ByteStackConcatCNN base learner.")

        self.base_learners = nn.ModuleList(ova_base_learners)

        # Freeze every parameter in the base CNNs
        for base_model in self.base_learners:
            base_model.eval()
            for param in base_model.parameters():
                param.requires_grad = False

        total_embed_dim = sum(base.embed_dim for base in self.base_learners)
        self.embed_dim = 32
        self.meta_layers = nn.Sequential(
            nn.Linear(total_embed_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
        )
        self.meta_classifier = nn.Linear(32, num_classes)

    def train(self, mode=True):
        """Train only the meta-learner while keeping all frozen base CNNs in eval mode."""
        super().train(mode)
        for base_model in self.base_learners:
            base_model.eval()
        return self

    def extract_embeddings(self, x):
        with torch.no_grad():
            base_embeddings = [base.extract_embeddings(x) for base in self.base_learners]
            joined = torch.cat(base_embeddings, dim=1)
        return self.meta_layers(joined)

    def forward(self, x):
        return self.meta_classifier(self.extract_embeddings(x))


def logits_to_probs(logits):
    """Turn raw model output scores (logits) into probabilities that sum to 1."""
    return F.softmax(logits, dim=-1)
