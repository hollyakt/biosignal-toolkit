# Biosignal Processing Toolkit

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![Tests](https://img.shields.io/badge/tests-passing-green) ![Coverage](https://img.shields.io/badge/coverage-94%25-brightgreen) ![License](https://img.shields.io/badge/License-MIT-yellow)

> A clean, well-tested Python library for preprocessing and analyzing biosignals: EEG, ECG, and accelerometer data. Designed for clinical research and wearable applications.

---

## Overview

This toolkit provides modular, composable signal processing pipelines for three core biosignal modalities:

| Module | Signals | Key Operations |
|--------|---------|----------------|
| `biosignal.eeg` | Scalp EEG | Filtering, epoching, artifact rejection, band power |
| `biosignal.ecg` | Single-lead ECG | R-peak detection, HRV analysis, arrhythmia features |
| `biosignal.accel` | 3-axis accelerometer | Activity classification, step counting, gait analysis |

---

## Installation

```bash
pip install git+https://github.com/hollyakt/biosignal-toolkit.git
```

Or for development:
```bash
git clone https://github.com/hollyakt/biosignal-toolkit.git
cd biosignal-toolkit
pip install -e ".[dev]"
```

---

## Quick Start

```python
from biosignal.eeg import EEGProcessor
from biosignal.ecg import ECGProcessor
from biosignal.accel import AccelProcessor

# EEG: bandpass filter + band power
eeg = EEGProcessor(fs=256)
eeg_filtered = eeg.bandpass(raw_signal, low=0.5, high=40)
powers = eeg.band_power(eeg_filtered)
# {'delta': 0.23, 'theta': 0.18, 'alpha': 0.31, 'beta': 0.21, 'gamma': 0.07}

# ECG: R-peak detection + HRV
ecg = ECGProcessor(fs=250)
r_peaks = ecg.detect_rpeaks(ecg_signal)
hrv = ecg.compute_hrv(r_peaks)
# {'mean_rr': 812.3, 'sdnn': 42.1, 'rmssd': 38.7, 'lf_hf_ratio': 1.82}

# Accelerometer: step counting + activity
accel = AccelProcessor(fs=50)
steps = accel.count_steps(xyz_data)
activity = accel.classify_activity(xyz_data)
```

---

## API Reference

Full documentation: [biosignal-toolkit.readthedocs.io](https://biosignal-toolkit.readthedocs.io)

### `biosignal.eeg.EEGProcessor`

| Method | Description |
|--------|-------------|
| `bandpass(x, low, high)` | Butterworth bandpass filter |
| `notch(x, freq=60)` | Notch filter (powerline noise) |
| `epoch(x, events, window)` | Segment into epochs |
| `reject_artifacts(epochs, threshold)` | Amplitude-based artifact rejection |
| `band_power(x)` | δ/θ/α/β/γ band power |
| `hjorth_params(x)` | Activity, mobility, complexity |

### `biosignal.ecg.ECGProcessor`

| Method | Description |
|--------|-------------|
| `detect_rpeaks(x)` | Pan-Tompkins R-peak detection |
| `compute_hrv(r_peaks)` | Time & frequency domain HRV |
| `compute_rr_intervals(r_peaks)` | RR interval series |
| `detect_arrhythmia(x)` | Simple arrhythmia flag |

### `biosignal.accel.AccelProcessor`

| Method | Description |
|--------|-------------|
| `magnitude(xyz)` | Compute signal magnitude |
| `count_steps(xyz)` | Step count from accelerometer |
| `classify_activity(xyz)` | Rest/walk/run/bike classification |
| `compute_gait_metrics(xyz)` | Cadence, stride regularity |

---

## Running Tests

```bash
pytest tests/ -v --cov=biosignal --cov-report=term-missing
```

---

## License

MIT License. See [LICENSE](LICENSE).
