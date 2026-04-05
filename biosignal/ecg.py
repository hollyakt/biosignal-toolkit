"""
ECG Signal Processing Module.

Implements Pan-Tompkins R-peak detection, HRV analysis (time and frequency domain),
and basic arrhythmia flagging for single-lead ECG recordings.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal


class ECGProcessor:
    """
    Processor for single-lead ECG signals.

    Args:
        fs: Sampling frequency in Hz (typical: 250, 360, 500).
    """

    def __init__(self, fs: float = 250.0):
        self.fs = fs
        self.nyq = fs / 2.0

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        """
        Standard ECG preprocessing.
        1. Bandpass 5–15 Hz (isolates QRS complex)
        2. Derivative to enhance slope
        3. Squaring (all positive, amplify large slopes)
        4. Moving window integration
        """
        # 1. Bandpass
        sos = signal.butter(2, [5 / self.nyq, 15 / self.nyq],
                            btype="bandpass", output="sos")
        filtered = signal.sosfiltfilt(sos, x)

        # 2. Derivative (5-point)
        diff = np.diff(filtered, prepend=filtered[0])

        # 3. Squaring
        squared = diff ** 2

        # 4. Moving window integration (150ms window)
        window = int(0.15 * self.fs)
        integrated = np.convolve(squared, np.ones(window) / window, mode="same")

        return integrated

    def detect_rpeaks(
        self,
        x: np.ndarray,
        min_distance_sec: float = 0.25,
    ) -> np.ndarray:
        """
        Detect R-peaks using Pan-Tompkins algorithm.

        Args:
            x:                 1D ECG signal.
            min_distance_sec:  Minimum physiological RR interval (seconds).
                               Default 0.25s = max 240 bpm.

        Returns:
            Array of R-peak sample indices.
        """
        integrated = self.preprocess(x)
        min_distance = int(min_distance_sec * self.fs)

        # Find peaks in integrated signal
        peaks, properties = signal.find_peaks(
            integrated,
            height=np.percentile(integrated, 75),
            distance=min_distance,
        )

        # Refine: find true R-peak maximum in original signal within ±50ms
        window = int(0.05 * self.fs)
        r_peaks = []
        for p in peaks:
            start = max(0, p - window)
            end = min(len(x), p + window)
            local_max = start + np.argmax(np.abs(x[start:end]))
            r_peaks.append(local_max)

        return np.array(sorted(set(r_peaks)), dtype=int)

    def compute_rr_intervals(self, r_peaks: np.ndarray) -> np.ndarray:
        """
        Compute RR interval series from R-peak positions.

        Returns:
            RR intervals in milliseconds.
        """
        return np.diff(r_peaks) / self.fs * 1000.0  # ms

    def compute_hrv(self, r_peaks: np.ndarray) -> Dict[str, float]:
        """
        Compute time-domain and frequency-domain HRV metrics.

        Time domain:
            mean_rr:    Mean RR interval (ms)
            sdnn:       Standard deviation of RR intervals (ms)
            rmssd:      Root mean square of successive differences (ms)
            pnn50:      Percentage of successive differences > 50ms
            mean_hr:    Mean heart rate (bpm)

        Frequency domain (Welch, 4Hz resampled):
            vlf_power:  Very low frequency power (0.003–0.04 Hz)
            lf_power:   Low frequency power (0.04–0.15 Hz)
            hf_power:   High frequency power (0.15–0.4 Hz)
            lf_hf_ratio: LF/HF ratio (sympathovagal balance)

        Args:
            r_peaks: Array of R-peak indices.

        Returns:
            Dict of HRV metrics.
        """
        if len(r_peaks) < 4:
            return {}

        rr = self.compute_rr_intervals(r_peaks)

        # Time domain
        mean_rr = float(np.mean(rr))
        sdnn = float(np.std(rr, ddof=1))
        diff_rr = np.diff(rr)
        rmssd = float(np.sqrt(np.mean(diff_rr ** 2)))
        pnn50 = float(np.mean(np.abs(diff_rr) > 50) * 100)
        mean_hr = float(60000.0 / mean_rr)

        # Frequency domain: resample to 4Hz evenly-spaced series
        try:
            t_rr = np.cumsum(rr) / 1000.0  # cumulative time in seconds
            fs_resample = 4.0
            t_uniform = np.arange(t_rr[0], t_rr[-1], 1.0 / fs_resample)
            rr_uniform = np.interp(t_uniform, t_rr, rr)

            freqs, psd = signal.welch(rr_uniform, fs=fs_resample, nperseg=min(len(rr_uniform), 256))

            def band_power(f_low, f_high):
                idx = (freqs >= f_low) & (freqs < f_high)
                return float(np.trapz(psd[idx], freqs[idx]))

            vlf = band_power(0.003, 0.04)
            lf = band_power(0.04, 0.15)
            hf = band_power(0.15, 0.40)
            lf_hf = lf / (hf + 1e-10)
        except Exception:
            vlf = lf = hf = lf_hf = float("nan")

        return {
            "mean_rr_ms": mean_rr,
            "sdnn_ms": sdnn,
            "rmssd_ms": rmssd,
            "pnn50_pct": pnn50,
            "mean_hr_bpm": mean_hr,
            "vlf_power": vlf,
            "lf_power": lf,
            "hf_power": hf,
            "lf_hf_ratio": lf_hf,
        }

    def detect_arrhythmia(self, r_peaks: np.ndarray) -> Dict[str, bool]:
        """
        Simple rule-based arrhythmia flagging.

        Flags:
            bradycardia:  Mean HR < 60 bpm
            tachycardia:  Mean HR > 100 bpm
            irregular:    CV of RR intervals > 0.2 (atrial fibrillation proxy)
            long_pause:   Any RR > 2× median RR

        Args:
            r_peaks: Array of R-peak indices.

        Returns:
            Dict of {arrhythmia_type: bool}.
        """
        if len(r_peaks) < 3:
            return {"insufficient_data": True}

        rr = self.compute_rr_intervals(r_peaks)
        mean_hr = 60000.0 / np.mean(rr)
        cv = float(np.std(rr) / np.mean(rr))
        median_rr = float(np.median(rr))

        return {
            "bradycardia": bool(mean_hr < 60),
            "tachycardia": bool(mean_hr > 100),
            "irregular_rhythm": bool(cv > 0.2),
            "long_pause": bool(np.any(rr > 2 * median_rr)),
        }
