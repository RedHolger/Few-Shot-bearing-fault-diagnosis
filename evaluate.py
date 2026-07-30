"""
Evaluation: standard few-shot accuracy + leave-one-fault-out generalization.
"""

import sys
import yaml
import argparse
import numpy as np
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from data.fewshot_sampler import FewShotDataset, EpisodicSampler
from models.prototypical_net import PrototypicalNetwork
from utils.metrics import compute_accuracy, compute_confusion_matrix


def load_configs():
    config_dir = Path("configs")
    config = {}
    for fname in ["train.yaml", "model.yaml", "dataset.yaml", "inference.yaml"]:
        with open(config_dir / fname) as f:
            config.update(yaml.safe_load(f))
    return config


def load_checkpoint(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model


@torch.no_grad()
def evaluate_standard(model, sampler, device, n_episodes=500):
    model.eval()
    all_preds, all_targets = [], []
    n_way = sampler.n_way

    for _ in range(n_episodes):
        support_x, support_y, query_x, query_y = sampler.sample_episode()
        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)

        prototypes = model.compute_prototypes(support_x, support_y, n_way)
        logits, _ = model.classify(query_x, prototypes)
        preds = logits.argmax(dim=1)

        all_preds.append(preds.cpu())
        all_targets.append(query_y.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    acc = compute_accuracy(all_preds, all_targets)
    cm = compute_confusion_matrix(all_preds, all_targets, n_way)
    return acc, cm


@torch.no_grad()
def evaluate_unseen_fault(model, sampler_known, sampler_unseen, device, n_episodes=200):
    """Evaluate model on an unseen fault class (leave-one-fault-out)."""
    model.eval()
    confidences = []
    predicted_classes = []

    for _ in range(n_episodes):
        # Sample support from known classes
        support_x, support_y, _, _ = sampler_known.sample_episode()
        # Sample query from unseen class
        _, _, query_x, query_y = sampler_unseen.sample_episode()

        support_x, support_y = support_x.to(device), support_y.to(device)
        query_x, query_y = query_x.to(device), query_y.to(device)

        prototypes = model.compute_prototypes(support_x, support_y, sampler_known.n_way)
        logits, _ = model.classify(query_x, prototypes)
        probs = torch.softmax(logits, dim=1)
        max_probs, preds = probs.max(dim=1)

        confidences.extend(max_probs.cpu().tolist())
        predicted_classes.extend(preds.cpu().tolist())

    avg_confidence = np.mean(confidences)
    # For unseen faults, we want low confidence / high entropy
    return {
        "avg_confidence": avg_confidence,
        "prediction_distribution": np.bincount(predicted_classes, minlength=sampler_known.n_way).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="experiments/saved_models/best.pt")
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()

    cfg = load_configs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    windows = np.load("data/processed/windows.npy")
    labels = np.load("data/processed/labels.npy")

    # Build full sampler
    dataset = FewShotDataset(windows, labels)
    sampler = EpisodicSampler(dataset, n_way=cfg["n_way"], k_shot=cfg["k_shot"], k_query=cfg["k_query"])

    # Model
    model = PrototypicalNetwork(cfg["model"])
    model = load_checkpoint(model, args.checkpoint)
    model = model.to(device)
    print(f"Loaded checkpoint: {args.checkpoint}")

    # Standard evaluation
    acc, cm = evaluate_standard(model, sampler, device, n_episodes=args.episodes)
    print(f"\n=== Standard {cfg['n_way']}-way {cfg['k_shot']}-shot ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    # Leave-one-fault-out evaluation
    unseen = cfg.get("unseen_fault", "ball")
    print(f"\n=== Leave-One-Fault-Out (unseen: {unseen}) ===")
    # Filter out unseen class
    label_map_path = Path("data/processed/label_map.yaml")
    if label_map_path.exists():
        with open(label_map_path) as f:
            label_map = yaml.safe_load(f)
        unseen_id = label_map.get(unseen)
        if unseen_id is not None:
            mask_known = labels != unseen_id
            mask_unseen = labels == unseen_id
            dataset_known = FewShotDataset(windows[mask_known], labels[mask_known])
            dataset_unseen = FewShotDataset(windows[mask_unseen], labels[mask_unseen])
            sampler_known = EpisodicSampler(dataset_known, n_way=cfg["n_way"], k_shot=cfg["k_shot"], k_query=cfg["k_query"])
            sampler_unseen = EpisodicSampler(dataset_unseen, n_way=1, k_shot=cfg["k_shot"], k_query=cfg["k_query"])
            result = evaluate_unseen_fault(model, sampler_known, sampler_unseen, device)
            print(f"  Avg confidence on unseen fault: {result['avg_confidence']:.4f}")
            print(f"  Prediction distribution across known classes: {result['prediction_distribution']}")