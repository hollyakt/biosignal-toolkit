"""Unit tests for EEG processor."""

import numpy as np
import pytest
from biosignal.eeg import EEGProcessor, FREQUENCY_BANDS


FS = 256
T = 5  # seconds
N = FS * T


@pytest.fixture
def processor():
    return EEGProcessor(fs=FS)


@pytest.fixture
def sine_signal():
    """10 Hz sine wave (alpha band)."""
    t = np.linspace(0, T, N, endpoint=False)
    return np.sin(2 * np.pi * 10 * t)


@pytest.fixture
def noise_signal():
    np.random.seed(42)
    return np.random.randn(N)


class TestBandpass:
    def test_output_shape(self, processor, sine_signal):
        out = processor.bandpass(sine_signal, 8, 13)
        assert out.shape == sine_signal.shape

    def test_multichannel(self, processor, noise_signal):
        multi = np.stack([noise_signal] * 4)  # [4, T]
        out = processor.bandpass(multi, 0.5, 40)
        assert out.shape == multi.shape

    def test_attenuates_out_of_band(self, processor):
        """A 100 Hz signal should be attenuated by a 0.5–40 Hz bandpass."""
        t = np.linspace(0, T, N, endpoint=False)
        high_freq = np.sin(2 * np.pi * 100 * t)
        filtered = processor.bandpass(high_freq, 0.5, 40)
        assert np.std(filtered) < 0.1 * np.std(high_freq)

    def test_passband_preserved(self, processor, sine_signal):
        """A 10 Hz signal should pass through 8–13 Hz filter with minimal attenuation."""
        filtered = processor.bandpass(sine_signal, 8, 13)
        assert np.std(filtered) > 0.5 * np.std(sine_signal)

    def test_invalid_cutoffs_raise(self, processor, sine_signal):
        with pytest.raises(ValueError):
            processor.bandpass(sine_signal, 0, 40)
        with pytest.raises(ValueError):
            processor.bandpass(sine_signal, 1, FS)


class TestNotch:
    def test_output_shape(self, processor, noise_signal):
        out = processor.notch(noise_signal, freq=60)
        assert out.shape == noise_signal.shape

    def test_attenuates_60hz(self, processor):
        t = np.linspace(0, T, N, endpoint=False)
        powerline = np.sin(2 * np.pi * 60 * t)
        notched = processor.notch(powerline, freq=60)
        assert np.std(notched) < 0.1 * np.std(powerline)


class TestEpoch:
    def test_epoch_shape(self, processor, sine_signal):
        events = np.array([256, 512, 768])  # 3 events
        epochs = processor.epoch(sine_signal, events, tmin=-0.2, tmax=0.8)
        expected_len = int(0.2 * FS) + int(0.8 * FS)
        assert epochs.shape == (3, expected_len)

    def test_skips_boundary_events(self, processor, sine_signal):
        events = np.array([5, 256, N - 5])  # first and last near edges
        epochs = processor.epoch(sine_signal, events, tmin=-0.2, tmax=0.8)
        assert len(epochs) == 1  # only middle event has enough margin


class TestBandPower:
    def test_returns_all_bands(self, processor, noise_signal):
        powers = processor.band_power(noise_signal)
        assert set(powers.keys()) == set(FREQUENCY_BANDS.keys())

    def test_relative_powers_sum_to_one(self, processor, noise_signal):
        powers = processor.band_power(noise_signal, relative=True)
        total = sum(powers.values())
        assert abs(total - 1.0) < 0.05  # within 5% (bandpass filtering means not exact)

    def test_alpha_dominant_in_10hz_sine(self, processor, sine_signal):
        powers = processor.band_power(sine_signal)
        assert powers["alpha"] == max(powers.values())


class TestHjorthParams:
    def test_returns_three_values(self, processor, noise_signal):
        act, mob, comp = processor.hjorth_params(noise_signal)
        assert all(isinstance(v, float) for v in [act, mob, comp])

    def test_activity_is_variance(self, processor, noise_signal):
        act, _, _ = processor.hjorth_params(noise_signal)
        assert abs(act - np.var(noise_signal)) < 1e-10

    def test_all_positive(self, processor, noise_signal):
        act, mob, comp = processor.hjorth_params(noise_signal)
        assert act > 0
        assert mob > 0
        assert comp > 0


class TestArtifactRejection:
    def test_rejects_large_amplitude(self, processor):
        np.random.seed(42)
        clean = np.random.randn(5, 4, N) * 10
        artifact = clean.copy()
        artifact[2] *= 50  # one artifact epoch
        clean_epochs, mask = processor.reject_artifacts(artifact, threshold=100)
        assert len(clean_epochs) == 4
        assert mask.sum() == 4

    def test_keeps_all_clean(self, processor):
        np.random.seed(0)
        epochs = np.random.randn(10, 2, N) * 5
        clean, mask = processor.reject_artifacts(epochs, threshold=100)
        assert len(clean) == 10


class TestCAR:
    def test_output_shape(self, processor):
        x = np.random.randn(8, N)
        out = processor.common_average_reference(x)
        assert out.shape == x.shape

    def test_mean_near_zero(self, processor):
        x = np.random.randn(8, N)
        out = processor.common_average_reference(x)
        assert np.abs(out.mean(axis=0)).mean() < 1e-10
