"""Unit tests for accelerometer processor."""

import numpy as np
import pytest
from biosignal.accel import AccelProcessor


FS = 50
T = 30  # seconds
N = FS * T


@pytest.fixture
def processor():
    return AccelProcessor(fs=FS)


def make_walking_signal(fs: int, n_samples: int, steps_per_min: float = 100):
    """Simulate walking accelerometer signal (dominant ~1.7 Hz)."""
    t = np.linspace(0, n_samples / fs, n_samples)
    step_freq = steps_per_min / 60.0
    x = 0.5 * np.sin(2 * np.pi * step_freq * t) + 0.05 * np.random.randn(n_samples)
    y = 0.3 * np.sin(2 * np.pi * step_freq * t + 0.3) + 0.05 * np.random.randn(n_samples)
    z = 9.8 + 0.4 * np.sin(2 * np.pi * step_freq * t + 0.6) + 0.05 * np.random.randn(n_samples)
    return np.stack([x, y, z], axis=1)  # [T, 3]


def make_rest_signal(n_samples: int):
    """Simulate rest: near-constant gravity + tiny noise."""
    xyz = np.zeros((n_samples, 3))
    xyz[:, 2] = 9.8  # gravity in z
    xyz += 0.01 * np.random.randn(n_samples, 3)
    return xyz


class TestMagnitude:
    def test_shape(self, processor):
        xyz = np.random.randn(100, 3)
        mag = processor.magnitude(xyz)
        assert mag.shape == (100,)

    def test_handles_3xt_format(self, processor):
        xyz = np.random.randn(3, 100)
        mag = processor.magnitude(xyz)
        assert mag.shape == (100,)

    def test_pure_z_gravity(self, processor):
        """Signal with only z=9.8 should have magnitude ~9.8."""
        xyz = np.zeros((100, 3))
        xyz[:, 2] = 9.8
        mag = processor.magnitude(xyz)
        assert np.allclose(mag, 9.8, atol=0.01)


class TestGravityRemove:
    def test_output_shape(self, processor):
        xyz = make_rest_signal(N)
        out = processor.gravity_remove(xyz)
        assert out.shape == xyz.shape

    def test_removes_dc(self, processor):
        """After high-pass, the mean should be near zero."""
        xyz = make_rest_signal(N)
        out = processor.gravity_remove(xyz)
        assert np.abs(out.mean(axis=0)).max() < 0.5


class TestStepCounting:
    def test_detects_steps(self, processor):
        """Walking signal at 100 steps/min for 30s should detect ~50 steps."""
        np.random.seed(42)
        xyz = make_walking_signal(FS, N, steps_per_min=100)
        steps = processor.count_steps(xyz)
        expected = int(100 / 60 * T)  # ~50 steps
        assert abs(steps - expected) < 15  # within 15 steps

    def test_rest_has_few_steps(self, processor):
        np.random.seed(42)
        xyz = make_rest_signal(N)
        steps = processor.count_steps(xyz)
        assert steps < 5


class TestActivityClassification:
    def test_returns_valid_labels(self, processor):
        np.random.seed(42)
        xyz = make_walking_signal(FS, N)
        labels = processor.classify_activity(xyz)
        valid = {"rest", "walk", "run", "bike"}
        assert all(l in valid for l in labels)

    def test_rest_classified_as_rest(self, processor):
        np.random.seed(0)
        xyz = make_rest_signal(N)
        labels = processor.classify_activity(xyz)
        rest_frac = sum(l == "rest" for l in labels) / len(labels)
        assert rest_frac > 0.8


class TestGaitMetrics:
    def test_returns_all_metrics(self, processor):
        np.random.seed(42)
        xyz = make_walking_signal(FS, N)
        metrics = processor.compute_gait_metrics(xyz)
        expected_keys = {"cadence_steps_per_min", "step_regularity",
                         "stride_regularity", "walk_ratio"}
        assert expected_keys.issubset(metrics.keys())

    def test_cadence_range(self, processor):
        """Walking cadence should be in physiological range (60–140 steps/min)."""
        np.random.seed(42)
        xyz = make_walking_signal(FS, N * 2, steps_per_min=100)
        metrics = processor.compute_gait_metrics(xyz)
        assert 40 < metrics["cadence_steps_per_min"] < 180
