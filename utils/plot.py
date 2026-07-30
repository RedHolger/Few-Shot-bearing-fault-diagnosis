"""
Plotting utilities for the fault diagnosis project.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.manifold import TSNE
import torch


def plot_waveform(
    x: np.ndarray, title: str = "Vibration Signal", sampling_rate: int = 12000
):
    fig, ax = plt.subplots(figsize=(10, 2))
    t = np.arange(len(x)) / sampling_rate
    ax.plot(t, x, linewidth=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    return fig


def plot_spectrogram(freqs, times, Sxx_dB, title="Spectrogram"):
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.pcolormesh(times, freqs, Sxx_dB, shading="gouraud")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_title(title)
    return fig


def plot_embeddings(
    embeddings: torch.Tensor,
    labels: list,
    label_names: dict,
    title="t-SNE Embedding Space",
):
    Z = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(
        embeddings.cpu().numpy()
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    unique = list(set(labels))
    colors = sns.color_palette("husl", len(unique))
    for i, lbl in enumerate(unique):
        mask = [l == lbl for l in labels]
        ax.scatter(Z[mask, 0], Z[mask, 1], c=[colors[i]], label=label_names[lbl], alpha=0.7)
    ax.set_title(title)
    ax.legend()
    return fig


def plot_confusion_matrix(cm: np.ndarray, class_names: list, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    return fig


def plot_benchmark_table(data: dict):
    """Create a benchmark results figure."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    columns = ["Metric"] + [k for k in data.keys()]
    rows = list(data[next(iter(data))].keys())
    cell_text = [[r] + [f"{data[c][r]:.4f}" if isinstance(data[c][r], float) else str(data[c][r]) for c in data.keys()] for r in rows]
    table = ax.table(cellText=cell_text, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    ax.set_title("Benchmark Results", fontsize=14, fontweight="bold")
    return fig