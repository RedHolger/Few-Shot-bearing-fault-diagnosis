"""
Signal processing utilities for vibration analysis.
"""

import numpy as np
from scipy import signal, stats
from typing import Dict


def compute_fft(x: np.ndarray, sampling_rate: int = 12000):
    """Compute magnitude spectrum."""
    fft_vals = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sampling_rate)
    mag = np.abs(fft_vals)
    return freqs, mag


def compute_envelope(x: np.ndarray, sampling_rate: int = 12000, cutoff: float = 1000):
    """Hilbert envelope for demodulation."""
    analytic = signal.hilbert(x)
    envelope = np.abs(analytic)
    # Low-pass filter the envelope
    sos = signal.butter(4, cutoff, btype="low", fs=sampling_rate, output="sos")
    envelope_filtered = signal.sosfilt(sos, envelope)
    return envelope_filtered


def compute_statistical_features(x: np.ndarray) -> Dict[str, float]:
    """Extract statistical features from a vibration window."""
    return {
        "rms": np.sqrt(np.mean(x**2)),
        "peak": np.max(np.abs(x)),
        "crest_factor": np.max(np.abs(x)) / (np.sqrt(np.mean(x**2)) + 1e-8),
        "skewness": stats.skew(x),
        "kurtosis": stats.kurtosis(x),
        "std": np.std(x),
        "mean": np.mean(x),
        "energy": np.sum(x**2),
    }


def compute_spectrogram(
    x: np.ndarray, sampling_rate: int = 12000, nperseg: int = 256
):
    """Compute spectrogram for visualization."""
    freqs, times, Sxx = signal.spectrogram(x, fs=sampling_rate, nperseg=nperseg)
    return freqs, times, 10 * np.log10(Sxx + 1e-10)