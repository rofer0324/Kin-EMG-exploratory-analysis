"""Filtering helpers for EMG signals."""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt


POWERLINE_HZ = 60


def remove_dc_offset(x, axis=-1):
    """Remove the per-channel DC offset."""
    x = np.asarray(x)
    return x - np.mean(x, axis=axis, keepdims=True)


def bandpass(x, fs, low=20, high=300, order=2):
    """Apply a zero-phase Butterworth band-pass filter."""
    nyquist = fs / 2.0
    high = min(high, nyquist - 1.0)
    sos = butter(order, [low / nyquist, high / nyquist], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def notch(x, fs, f0=POWERLINE_HZ, q=30):
    """Apply a zero-phase notch filter for powerline interference."""
    b, a = iirnotch(w0=f0 / (fs / 2.0), Q=q)
    return filtfilt(b, a, x, axis=-1)


def rectify(x):
    """Apply wave rectification to the signal."""
    return np.abs(np.asarray(x))


def preprocess_emg(
    x,
    fs,
    low=20,
    high=300,
    order=2,
    powerline_hz=POWERLINE_HZ,
    notch_q=30,
):
    """Remove DC offset, apply band-pass filtering, then apply notch filtering."""
    x0 = remove_dc_offset(x, axis=1)
    x_band = bandpass(x0, fs=fs, low=low, high=high, order=order)
    return notch(x_band, fs=fs, f0=powerline_hz, q=notch_q)

