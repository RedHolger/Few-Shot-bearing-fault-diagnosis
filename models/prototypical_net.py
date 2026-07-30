"""
Prototypical Network for few-shot bearing fault diagnosis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1DBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, pool_size=3):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_ch)
        self.pool = nn.MaxPool1d(pool_size, stride=pool_size) if pool_size > 1 else nn.Identity()

    def forward(self, x):
        return self.pool(F.relu(self.bn(self.conv(x))))


class PrototypicalNetwork(nn.Module):
    """
    Conv1D encoder + prototype-based classifier.
    Uses Euclidean distance between query embeddings and class prototypes.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.embedding_dim = config["embedding_dim"]
        channels = config["conv_channels"]
        kernels = config["kernel_sizes"]
        strides = config["strides"]
        pools = config["pool_sizes"]
        self.distance = config.get("distance", "euclidean")

        blocks = []
        in_ch = 1  # single-channel vibration
        for i in range(len(channels)):
            blocks.append(
                Conv1DBlock(in_ch, channels[i], kernels[i], stride=strides[i], pool_size=pools[i])
            )
            in_ch = channels[i]

        self.encoder = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels[-1], self.embedding_dim)

    def forward(self, x):
        """Encode input into embedding vector."""
        x = self.encoder(x)        # (B, C, T)
        x = self.gap(x).squeeze(-1)  # (B, C)
        x = self.fc(x)              # (B, embedding_dim)
        return F.normalize(x, p=2, dim=1)

    def compute_prototypes(self, support_x, support_y, n_way):
        """Compute class prototypes from support set."""
        embeddings = self.forward(support_x)
        prototypes = []
        for i in range(n_way):
            mask = support_y == i
            class_embeddings = embeddings[mask]
            if len(class_embeddings) > 0:
                proto = class_embeddings.mean(dim=0)
            else:
                proto = torch.zeros(self.embedding_dim, device=support_x.device)
            prototypes.append(proto)
        return torch.stack(prototypes)

    def classify(self, query_x, prototypes):
        """Classify query set by nearest-prototype matching."""
        query_embeddings = self.forward(query_x)
        if self.distance == "euclidean":
            dists = torch.cdist(query_embeddings, prototypes)
            logits = -dists
        else:
            # Cosine similarity
            sims = query_embeddings @ prototypes.T
            logits = sims
        return logits, query_embeddings

    def loss(self, logits, query_y):
        return F.cross_entropy(logits, query_y)


class SiameseNetwork(nn.Module):
    """Siamese network alternative for verification-based few-shot."""

    def __init__(self, config: dict):
        super().__init__()
        self.encoder = PrototypicalNetwork(config)
        self.fc_sim = nn.Sequential(
            nn.Linear(config["embedding_dim"] * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward_pair(self, x1, x2):
        e1 = self.encoder.forward(x1)
        e2 = self.encoder.forward(x2)
        combined = torch.cat([e1, e2], dim=1)
        return torch.sigmoid(self.fc_sim(combined))