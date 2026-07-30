"""Tests for model forward pass."""

import torch
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestPrototypicalNetwork:
    def setup_method(self):
        with open("configs/model.yaml") as f:
            self.config = yaml.safe_load(f)["model"]
        from models.prototypical_net import PrototypicalNetwork
        self.model = PrototypicalNetwork(self.config)

    def test_forward_shape(self):
        x = torch.randn(4, 1, 2048)
        out = self.model(x)
        assert out.shape == (4, self.config["embedding_dim"])

    def test_prototypes_shape(self):
        x = torch.randn(10, 1, 2048)
        y = torch.arange(5).repeat_interleave(2)
        prototypes = self.model.compute_prototypes(x, y, 5)
        assert prototypes.shape == (5, self.config["embedding_dim"])

    def test_classify_shape(self):
        x = torch.randn(10, 1, 2048)
        y = torch.arange(5).repeat_interleave(2)
        q = torch.randn(15, 1, 2048)
        prototypes = self.model.compute_prototypes(x, y, 5)
        logits, embeddings = self.model.classify(q, prototypes)
        assert logits.shape == (15, 5)
        assert embeddings.shape == (15, self.config["embedding_dim"])

    def test_loss(self):
        x = torch.randn(10, 1, 2048)
        y = torch.arange(5).repeat_interleave(2)
        q = torch.randn(25, 1, 2048)
        qy = torch.arange(5).repeat_interleave(5)
        prototypes = self.model.compute_prototypes(x, y, 5)
        logits, _ = self.model.classify(q, prototypes)
        loss = self.model.loss(logits, qy)
        assert loss.item() > 0

    def test_gradient_flow(self):
        x = torch.randn(10, 1, 2048)
        y = torch.arange(5).repeat_interleave(2)
        q = torch.randn(25, 1, 2048)
        qy = torch.arange(5).repeat_interleave(5)
        prototypes = self.model.compute_prototypes(x, y, 5)
        logits, _ = self.model.classify(q, prototypes)
        loss = self.model.loss(logits, qy)
        loss.backward()
        assert all(p.grad is not None for p in self.model.encoder.parameters())