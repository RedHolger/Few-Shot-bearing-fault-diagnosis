"""
Inference: classify a single vibration window with embedding retrieval.
"""

import sys
import yaml
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from models.prototypical_net import PrototypicalNetwork
from data.fewshot_sampler import FewShotDataset, EpisodicSampler


class FewShotInference:
    """Wraps a trained PrototypicalNetwork for single-sample inference."""

    def __init__(self, checkpoint: str, config_dir: str = "configs"):
        config = {}
        for fname in ["model.yaml", "dataset.yaml", "inference.yaml"]:
            with open(Path(config_dir) / fname) as f:
                config.update(yaml.safe_load(f))
        self.config = config
        self.device = torch.device(config.get("device", "cpu"))

        self.model = PrototypicalNetwork(config["model"])
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        self.top_k = config.get("top_k", 5)
        self.support_embeddings = None
        self.support_labels = None
        self.label_names = None

    def set_support_set(self, support_x: torch.Tensor, support_y: torch.Tensor, label_names: dict = None):
        """Store support set prototypes and individual embeddings for retrieval."""
        self.support_embeddings = self.model(support_x.to(self.device))
        self.support_labels = support_y
        self.label_names = label_names or {}
        self.n_way = len(support_y.unique())
        self.prototypes = self.model.compute_prototypes(
            support_x.to(self.device), support_y.to(self.device), self.n_way
        )

    def predict(self, x: torch.Tensor):
        """Classify a single window and retrieve nearest support samples."""
        x = x.to(self.device).unsqueeze(0)  # (1, 1, T)
        logits, query_embedding = self.model.classify(x, self.prototypes)
        probs = F.softmax(logits, dim=1)
        pred = logits.argmax(dim=1).item()
        confidence = probs[0, pred].item()

        # Nearest support retrieval
        if self.support_embeddings is not None and self.top_k > 0:
            dists = torch.cdist(query_embedding, self.support_embeddings).squeeze(0)
            topk_indices = dists.argsort()[: self.top_k]
            neighbors = []
            for idx in topk_indices:
                neighbors.append({
                    "label": int(self.support_labels[idx].item()),
                    "label_name": self.label_names.get(
                        int(self.support_labels[idx].item()), str(int(self.support_labels[idx].item()))
                    ),
                    "distance": float(dists[idx].item()),
                })
        else:
            neighbors = []

        return {
            "prediction": pred,
            "confidence": confidence,
            "neighbors": neighbors,
            "probabilities": probs.squeeze(0).cpu().tolist(),
        }