"""
Accelerometer Signal Processing Module.

Supports 3-axis accelerometer data from wearable devices.
Provides step counting, activity classification, and gait analysis.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from sklearn.preprocessing import StandardScaler


# Activity classes
ACTIVITIES = ["rest", "walk", "run", "bike"]


class AccelProcessor:
    """
    Processor for 3-axis accelerometer signals.

    Args:
        fs: Sampling frequency in Hz (typical wearables: 25–100 Hz).
    """

    def __init__(self, fs: float = 50.0):
        self.fs = fs

    def magnitude(self, xyz: np.ndarray) -> np.ndarray:
        """
        Compute signal magnitude from 3-axis accelerometer.

        Args:
            xyz: Accelerometer data [T, 3] or [3, T].

        Returns:
            Magnitude signal [T].
        """
        if xyz.shape[0] == 3 and xyz.ndim == 2:
            xyz = xyz.T
        return np.sqrt((xyz ** 2).sum(axis=1))

    def gravity_remove(self, xyz: np.ndarray, cutoff: float = 0.5) -> np.ndarray:
        """
        Remove gravity component using a high-pass filter.

        Args:
            xyz:    Raw accelerometer [T, 3].
            cutoff: High-pass cutoff frequency in Hz.

        Returns:
            Dynamic (gravity-removed) acceleration [T, 3].
        """
        nyq = self.fs / 2.0
        sos = signal.butter(2, cutoff / nyq, btype="highpass", output="sos")
        return signal.sosfiltfilt(sos, xyz, axis=0)

    def count_steps(
        self,
        xyz: np.ndarray,
        min_freq: float = 0.5,
        max_freq: float = 3.0,
        threshold_factor: float = 0.5,
    ) -> int:
        """
        Count steps from accelerometer data using peak detection.

        Steps are detected as peaks in the magnitude signal after
        bandpass filtering to the walking frequency range (0.5–3 Hz).

        Args:
            xyz:              Accelerometer [T, 3].
            min_freq:         Low-frequency bound for step detection (Hz).
            max_freq:         High-frequency bound for step detection (Hz).
            threshold_factor: Minimum peak height as fraction of signal std.

        Returns:
            Estimated step count.
        """
        mag = self.magnitude(xyz)
        nyq = self.fs / 2.0

        sos = signal.butter(2, [min_freq / nyq, max_freq / nyq],
                            btype="bandpass", output="sos")
        mag_filtered = signal.sosfiltfilt(sos, mag)

        min_distance = int(0.33 * self.fs)  # min 0.33s between steps
        threshold = threshold_factor * np.std(mag_filtered)

        peaks, _ = signal.find_peaks(
            mag_filtered,
            height=threshold,
            distance=min_distance,
        )
        return len(peaks)

    def classify_activity(
        self,
        xyz: np.ndarray,
        window_sec: float = 5.0,
    ) -> List[str]:
        """
        Classify activity (rest/walk/run/bike) in sliding windows.

        Uses hand-crafted features + simple thresholding rules.
        For production use, train a classifier on labeled data.

        Args:
            xyz:        Accelerometer [T, 3].
            window_sec: Window length in seconds.

        Returns:
            List of activity labels per window.
        """
        window = int(window_sec * self.fs)
        step = window // 2
        dynamic = self.gravity_remove(xyz)
        mag = self.magnitude(dynamic)

        activities = []
        for start in range(0, len(mag) - window + 1, step):
            seg = mag[start:start + window]
            mean_mag = np.mean(np.abs(seg))
            std_mag = np.std(seg)
            freqs, psd = signal.welch(seg, fs=self.fs, nperseg=min(len(seg), 128))

            # Step frequency peak
            walk_range = (freqs >= 0.5) & (freqs <= 2.5)
            run_range = (freqs >= 2.5) & (freqs <= 4.0)
            walk_power = np.trapz(psd[walk_range], freqs[walk_range]) if walk_range.any() else 0
            run_power = np.trapz(psd[run_range], freqs[run_range]) if run_range.any() else 0

            # Heuristic classifier
            if mean_mag < 0.05:
                activities.append("rest")
            elif run_power > walk_power and std_mag > 1.5:
                activities.append("run")
            elif walk_power > 0.1 and std_mag > 0.3:
                activities.append("walk")
            else:
                activities.append("rest")

        return activities

    def compute_gait_metrics(self, xyz: np.ndarray) -> Dict[str, float]:
        """
        Compute gait analysis metrics from accelerometer data.

        Returns:
            Dict with:
                cadence_steps_per_min: Steps per minute
                step_regularity:       Autocorrelation at step period
                stride_regularity:     Autocorrelation at stride period
                walk_ratio:            Stride length / cadence
        """
        n_steps = self.count_steps(xyz)
        duration_min = len(xyz) / self.fs / 60.0
        cadence = n_steps / max(duration_min, 1e-6)

        mag = self.magnitude(self.gravity_remove(xyz))

        # Autocorrelation for regularity
        autocorr = np.correlate(mag - mag.mean(), mag - mag.mean(), mode="full")
        autocorr = autocorr[len(autocorr) // 2:]
        autocorr /= autocorr[0] + 1e-10

        step_period = int(self.fs * 60.0 / max(cadence, 1))
        stride_period = step_period * 2

        step_reg = float(autocorr[min(step_period, len(autocorr) - 1)])
        stride_reg = float(autocorr[min(stride_period, len(autocorr) - 1)])

        return {
            "cadence_steps_per_min": float(cadence),
            "step_regularity": step_reg,
            "stride_regularity": stride_reg,
            "walk_ratio": float(cadence / max(n_steps, 1)),
        }
