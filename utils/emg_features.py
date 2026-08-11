"""Feature extraction helpers for EMG signals."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np


DEFAULT_FEATURES = ("rms", "mav", "zc", "fft")


def _as_float_array(signal: Any) -> np.ndarray:
    """Return the signal as a floating-point numpy array."""
    x = np.asarray(signal, dtype=float)
    if x.size == 0:
        raise ValueError("EMG signal is empty.")
    return x


def rms(signal: Any, axis: int = -1) -> np.ndarray:
    """Compute root mean square along the sample axis."""
    x = _as_float_array(signal)
    return np.sqrt(np.nanmean(np.square(x), axis=axis))


def mav(signal: Any, axis: int = -1) -> np.ndarray:
    """Compute mean absolute value along the sample axis."""
    x = _as_float_array(signal)
    return np.nanmean(np.abs(x), axis=axis)


def zero_crossings(signal: Any, threshold: float = 0.0, axis: int = -1) -> np.ndarray:
    """
    Count zero crossings along the sample axis.

    A crossing is counted when consecutive samples change sign and the absolute
    difference between them is greater than or equal to ``threshold``. Use a
    small positive threshold to reduce noise-driven crossings.
    """
    x = np.moveaxis(_as_float_array(signal), axis, -1)
    if x.shape[-1] < 2:
        return np.zeros(x.shape[:-1], dtype=int)

    left = x[..., :-1]
    right = x[..., 1:]
    sign_change = (left * right) < 0
    enough_amplitude = np.abs(right - left) >= threshold
    valid = np.isfinite(left) & np.isfinite(right)
    return np.sum(sign_change & enough_amplitude & valid, axis=-1)


def fft_spectrum(signal: Any, fs: float, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the one-sided FFT amplitude spectrum.

    Returns
    -------
    freqs
        Frequency bins in Hz.
    amplitude
        One-sided amplitude spectrum with the same leading dimensions as the
        input signal and frequency bins on the last axis.
    """
    if fs <= 0:
        raise ValueError("Sampling frequency fs must be positive.")

    x = np.moveaxis(_as_float_array(signal), axis, -1)
    n_samples = x.shape[-1]
    if n_samples < 2:
        raise ValueError("FFT requires at least two samples.")

    clean = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    spectrum = np.fft.rfft(clean, axis=-1)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    amplitude = np.abs(spectrum) / n_samples

    if n_samples % 2 == 0:
        amplitude[..., 1:-1] *= 2.0
    else:
        amplitude[..., 1:] *= 2.0
    return freqs, amplitude


def fft_features(signal: Any, fs: float, axis: int = -1) -> dict[str, np.ndarray]:
    """
    Summarize FFT information into frequency-domain features.

    The returned dictionary includes dominant frequency, mean frequency, median
    frequency and total spectral power for each channel/trace.
    """
    freqs, amplitude = fft_spectrum(signal, fs=fs, axis=axis)
    power = np.square(amplitude)
    total_power = np.sum(power, axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_frequency = np.sum(power * freqs, axis=-1) / total_power

    cumulative_power = np.cumsum(power, axis=-1)
    half_power = total_power[..., np.newaxis] / 2.0
    median_idx = np.argmax(cumulative_power >= half_power, axis=-1)
    median_frequency = freqs[median_idx]
    dominant_frequency = freqs[np.argmax(power, axis=-1)]

    no_power = total_power <= 0
    mean_frequency = np.where(no_power, 0.0, mean_frequency)
    median_frequency = np.where(no_power, 0.0, median_frequency)
    dominant_frequency = np.where(no_power, 0.0, dominant_frequency)

    return {
        "fft_dominant_frequency": dominant_frequency,
        "fft_mean_frequency": mean_frequency,
        "fft_median_frequency": median_frequency,
        "fft_total_power": total_power,
    }


def extract_emg_features(
    signal: Any,
    fs: float | None = None,
    features: Iterable[str] = DEFAULT_FEATURES,
    axis: int = -1,
    zc_threshold: float = 0.0,
) -> dict[str, np.ndarray]:
    """
    Extract selected EMG features from a signal.

    Parameters
    ----------
    signal
        EMG array. For this project, trials are usually shaped as
        ``(channels, samples)``, so the default ``axis=-1`` works per channel.
    fs
        Sampling frequency in Hz. Required when ``features`` includes ``fft``.
    features
        Iterable with any of: ``rms``, ``mav``, ``zc``, ``fft``.
    axis
        Sample axis.
    zc_threshold
        Minimum difference between consecutive samples for a zero crossing.
    """
    requested = tuple(feature.lower() for feature in features)
    unknown = sorted(set(requested) - set(DEFAULT_FEATURES))
    if unknown:
        raise ValueError(f"Unknown EMG features: {', '.join(unknown)}")

    output: dict[str, np.ndarray] = {}
    if "rms" in requested:
        output["rms"] = rms(signal, axis=axis)
        
    if "mav" in requested:
        output["mav"] = mav(signal, axis=axis)
        
    if "zc" in requested:
        output["zc"] = zero_crossings(signal, threshold=zc_threshold, axis=axis)
        
    if "fft" in requested:
        if fs is None:
            raise ValueError("fs is required to extract FFT features.")
        output.update(fft_features(signal, fs=fs, axis=axis))

    return output
