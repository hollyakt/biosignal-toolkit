"""Unit tests for ECG processor."""

import numpy as np
import pytest
from biosignal.ecg import ECGProcessor


FS = 250
T = 10  # seconds
N = FS * T


@pytest.fixture
def processor():
    return ECGProcessor(fs=FS)


def make_synthetic_ecg(fs: int, n_samples: int, hr_bpm: float = 70, noise: float = 0.05):
    """
    Generate a simple synthetic ECG signal with known R-peak locations.
    Models each beat as a Gaussian QRS complex.
    """
    t = np.linspace(0, n_samples / fs, n_samples)
    rr_sec = 60.0 / hr_bpm
    beat_times = np.arange(rr_sec / 2, t[-1], rr_sec)
    ecg = np.zeros(n_samples)
    r_peak_indices = []
    for bt in beat_times:
        idx = int(bt * fs)
        if 0 <= idx < n_samples:
            window = np.arange(max(0, idx - 30), min(n_samples, idx + 30))
            ecg[window] += 1.5 * np.exp(-((window - idx) ** 2) / (2 * 5**2))
            r_peak_indices.append(idx)
    ecg += noise * np.random.randn(n_samples)
    return ecg, np.array(r_peak_indices)


class TestRPeakDetection:
    def test_detects_known_peaks(self, processor):
        np.random.seed(42)
        ecg, true_peaks = make_synthetic_ecg(FS, N, hr_bpm=70)
        detected = processor.detect_rpeaks(ecg)
        # Allow 50ms tolerance
        tolerance = int(0.05 * FS)
        matched = sum(
            any(abs(tp - dp) <= tolerance for dp in detected)
            for tp in true_peaks
        )
        sensitivity = matched / len(true_peaks)
        assert sensitivity > 0.8, f"Sensitivity {sensitivity:.2f} < 0.8"

    def test_output_is_sorted(self, processor):
        np.random.seed(1)
        ecg, _ = make_synthetic_ecg(FS, N, hr_bpm=60)
        peaks = processor.detect_rpeaks(ecg)
        assert np.all(np.diff(peaks) > 0)

    def test_output_within_bounds(self, processor):
        np.random.seed(2)
        ecg, _ = make_synthetic_ecg(FS, N)
        peaks = processor.detect_rpeaks(ecg)
        assert np.all(peaks >= 0)
        assert np.all(peaks < N)


class TestRRIntervals:
    def test_correct_rr_for_70bpm(self, processor):
        """At 70 bpm, mean RR should be ~857 ms."""
        np.random.seed(42)
        ecg, _ = make_synthetic_ecg(FS, N * 3, hr_bpm=70, noise=0.01)
        peaks = processor.detect_rpeaks(ecg)
        rr = processor.compute_rr_intervals(peaks)
        assert abs(rr.mean() - 857) < 50  # within 50ms

    def test_rr_length(self, processor):
        peaks = np.array([100, 350, 600, 850])
        rr = processor.compute_rr_intervals(peaks)
        assert len(rr) == len(peaks) - 1


class TestHRV:
    def test_returns_all_metrics(self, processor):
        np.random.seed(42)
        ecg, _ = make_synthetic_ecg(FS, N * 5, hr_bpm=65)
        peaks = processor.detect_rpeaks(ecg)
        hrv = processor.compute_hrv(peaks)
        expected_keys = {"mean_rr_ms", "sdnn_ms", "rmssd_ms", "pnn50_pct",
                         "mean_hr_bpm", "lf_power", "hf_power", "lf_hf_ratio"}
        assert expected_keys.issubset(hrv.keys())

    def test_hr_matches_known_bpm(self, processor):
        np.random.seed(42)
        ecg, _ = make_synthetic_ecg(FS, N * 5, hr_bpm=72, noise=0.01)
        peaks = processor.detect_rpeaks(ecg)
        hrv = processor.compute_hrv(peaks)
        assert abs(hrv["mean_hr_bpm"] - 72) < 5

    def test_empty_peaks_returns_empty(self, processor):
        hrv = processor.compute_hrv(np.array([100]))
        assert hrv == {}


class TestArrhythmia:
    def test_normal_sinus_no_flags(self, processor):
        """Normal 70 bpm should not flag bradycardia or tachycardia."""
        np.random.seed(42)
        ecg, _ = make_synthetic_ecg(FS, N * 3, hr_bpm=70)
        peaks = processor.detect_rpeaks(ecg)
        flags = processor.detect_arrhythmia(peaks)
        assert not flags.get("bradycardia", False)
        assert not flags.get("tachycardia", False)

    def test_slow_hr_flags_bradycardia(self, processor):
        np.random.seed(42)
        ecg, _ = make_synthetic_ecg(FS, N * 3, hr_bpm=45)
        peaks = processor.detect_rpeaks(ecg)
        flags = processor.detect_arrhythmia(peaks)
        assert flags.get("bradycardia", False)

    def test_fast_hr_flags_tachycardia(self, processor):
        np.random.seed(42)
        ecg, _ = make_synthetic_ecg(FS, N * 3, hr_bpm=120)
        peaks = processor.detect_rpeaks(ecg)
        flags = processor.detect_arrhythmia(peaks)
        assert flags.get("tachycardia", False)
