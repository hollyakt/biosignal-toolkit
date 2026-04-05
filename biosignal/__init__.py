"""
Biosignal Processing Toolkit

A modular Python library for EEG, ECG, and accelerometer signal analysis.
"""

__version__ = "0.1.0"
__author__ = "hollyakt"

from biosignal.eeg import EEGProcessor
from biosignal.ecg import ECGProcessor
from biosignal.accel import AccelProcessor

__all__ = ["EEGProcessor", "ECGProcessor", "AccelProcessor"]
