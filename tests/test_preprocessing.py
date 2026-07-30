"""Tests for data preprocessing."""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestPreprocessing:
    def test_windows_exist(self):
        assert Path("data/processed/windows.npy").exists()
        assert Path("data/processed/labels.npy").exists()

    def test_windows_shape(self):
        windows = np.load("data/processed/windows.npy")
        assert windows.ndim == 2
        assert windows.shape[1] > 0

    def test_labels_shape(self):
        windows = np.load("data/processed/windows.npy")
        labels = np.load("data/processed/labels.npy")
        assert len(windows) == len(labels)


class TestFewShotSampler:
    def test_sampler(self):
        from data.fewshot_sampler import FewShotDataset, EpisodicSampler

        windows = np.random.randn(1000, 2048).astype(np.float32)
        labels = np.random.randint(0, 5, size=1000)
        dataset = FewShotDataset(windows, labels)
        sampler = EpisodicSampler(dataset, n_way=5, k_shot=5, k_query=15)
        s_x, s_y, q_x, q_y = sampler.sample_episode()
        assert s_x.shape[0] == 5 * 5
        assert q_x.shape[0] == 5 * 15
        assert s_y.shape[0] == 5 * 5
        assert q_y.shape[0] == 5 * 15