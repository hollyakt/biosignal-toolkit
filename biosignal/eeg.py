"""
EEG Signal Processing Module.

Provides filtering, epoching, artifact rejection, and feature extraction
for multi-channel scalp EEG recordings.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.stats import kurtosis, skew


# Standard EEG frequency bands (Hz)
FREQUENCY_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 100.0),
}


class EEGProcessor:
    """
    Processor for single or multi-channel EEG signals.

    Args:
        fs: Sampling frequency in Hz.
    """

    def __init__(self, fs: float = 256.0):
        self.fs = fs
        self.nyq = fs / 2.0

    def bandpass(
        self,
        x: np.ndarray,
        low: float = 0.5,
        high: float = 40.0,
        order: int = 4,
    ) -> np.ndarray:
        """
        Apply a zero-phase Butterworth bandpass filter.

        Args:
            x:     Signal array [..., T] where last axis is time.
            low:   Low-frequency cutoff (Hz).
            high:  High-frequency cutoff (Hz).
            order: Filter order.

        Returns:
            Filtered signal, same shape as input.
        """
        if low <= 0 or high >= self.nyq:
            raise ValueError(f"Cutoffs must be in (0, {self.nyq}) Hz; got [{low}, {high}]")
        sos = signal.butter(order, [low / self.nyq, high / self.nyq],
                            btype="bandpass", output="sos")
        return signal.sosfiltfilt(sos, x, axis=-1)

    def notch(self, x: np.ndarray, freq: float = 60.0, q: float = 30.0) -> np.ndarray:
        """
        Apply a notch filter to remove powerline interference.

        Args:
            x:    Signal array [..., T].
            freq: Notch frequency in Hz (60 Hz USA/Canada, 50 Hz Europe).
            q:    Quality factor (higher = narrower notch).

        Returns:
            Filtered signal.
        """
        b, a = signal.iirnotch(freq / self.nyq, Q=q)
        return signal.filtfilt(b, a, x, axis=-1)

    def epoch(
        self,
        x: np.ndarray,
        events: np.ndarray,
        tmin: float = -0.2,
        tmax: float = 0.8,
    ) -> np.ndarray:
        """
        Segment continuous EEG into epochs around event markers.

        Args:
            x:       Continuous EEG [C, T] or [T].
            events:  1D array of event sample indices.
            tmin:    Epoch start relative to event (seconds).
            tmax:    Epoch end relative to event (seconds).

        Returns:
            Epochs array [N_epochs, C, samples] or [N_epochs, samples].
        """
        n_pre = int(abs(tmin) * self.fs)
        n_post = int(tmax * self.fs)
        epoch_len = n_pre + n_post
        epochs = []
        for ev in events:
            start = ev - n_pre
            end = ev + n_post
            if start >= 0 and end <= x.shape[-1]:
                epochs.append(x[..., start:end])
        return np.stack(epochs, axis=0) if epochs else np.empty((0, epoch_len))

    def reject_artifacts(
        self, epochs: np.ndarray, threshold: float = 100.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove epochs where peak-to-peak amplitude exceeds threshold.

        Args:
            epochs:    Epochs [N, C, T] or [N, T].
            threshold: Rejection threshold in microvolts.

        Returns:
            (clean_epochs, keep_mask)
        """
        if epochs.ndim == 3:
            ptp = np.ptp(epochs, axis=-1).max(axis=-1)  # max over channels
        else:
            ptp = np.ptp(epochs, axis=-1)
        keep = ptp < threshold
        return epochs[keep], keep

    def band_power(
        self,
        x: np.ndarray,
        bands: Optional[Dict] = None,
        relative: bool = True,
    ) -> Dict[str, float]:
        """
        Compute frequency band power using Welch's method.

        Args:
            x:        1D signal array [T].
            bands:    Dict of {name: (low_hz, high_hz)}. Defaults to standard EEG bands.
            relative: If True, normalize by total power.

        Returns:
            Dict of {band_name: power}.
        """
        bands = bands or FREQUENCY_BANDS
        freqs, psd = signal.welch(x, fs=self.fs, nperseg=min(len(x), 256))

        total_power = np.trapz(psd, freqs)
        powers = {}
        for name, (low, high) in bands.items():
            idx = (freqs >= low) & (freqs <= high)
            power = np.trapz(psd[idx], freqs[idx])
            powers[name] = float(power / total_power if relative else power)

        return powers

    def hjorth_params(self, x: np.ndarray) -> Tuple[float, float, float]:
        """
        Compute Hjorth parameters for a 1D signal.

        Returns:
            (activity, mobility, complexity)
            - Activity: variance of signal
            - Mobility: ratio of std of first derivative to std of signal
            - Complexity: ratio of mobility of first derivative to mobility of signal
        """
        activity = float(np.var(x))
        d1 = np.diff(x)
        d2 = np.diff(d1)
        mobility = float(np.sqrt(np.var(d1) / (activity + 1e-10)))
        mobility_d1 = float(np.sqrt(np.var(d2) / (np.var(d1) + 1e-10)))
        complexity = float(mobility_d1 / (mobility + 1e-10))
        return activity, mobility, complexity

    def spectral_entropy(self, x: np.ndarray) -> float:
        """Compute normalized spectral entropy of a 1D signal."""
        _, psd = signal.welch(x, fs=self.fs, nperseg=min(len(x), 256))
        psd_norm = psd / (psd.sum() + 1e-10)
        return float(-np.sum(psd_norm * np.log2(psd_norm + 1e-10)))

    def common_average_reference(self, x: np.ndarray) -> np.ndarray:
        """
        Re-reference multi-channel EEG to common average.

        Args:
            x: Multi-channel EEG [C, T].

        Returns:
            CAR-referenced EEG [C, T].
        """
        return x - x.mean(axis=0, keepdims=True)
