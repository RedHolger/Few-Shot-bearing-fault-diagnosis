"""
Evaluation metrics for few-shot classification.
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    return (preds == targets).float().mean().item()


def compute_confusion_matrix(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> np.ndarray:
    return confusion_matrix(
        targets.cpu().numpy(), preds.cpu().numpy(), labels=range(num_classes)
    )


def compute_f1(preds: torch.Tensor, targets: torch.Tensor, average: str = "macro") -> float:
    return f1_score(targets.cpu().numpy(), preds.cpu().numpy(), average=average)


def compute_class_accuracy(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> dict:
    cm = compute_confusion_matrix(preds, targets, num_classes)
    accs = {}
    for i in range(num_classes):
        total = cm[i, :].sum()
        accs[i] = cm[i, i] / total if total > 0 else 0.0
    return accs