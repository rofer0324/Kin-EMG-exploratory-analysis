"""MAT loading helpers for HDsEMG recordings."""

from dataclasses import dataclass
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


N_CH = 128


@dataclass
class EMGTrialRef:
    """Mutable reference to one EMG trial inside a loaded MAT dictionary."""

    name: str
    array: np.ndarray
    channel_axis: int
    path: str

    @property
    def n_samples(self):
        return int(self.array.shape[1 - self.channel_axis])

    def as_128xn(self):
        signal = np.asarray(self.array)
        return signal if self.channel_axis == 0 else signal.T

    def update_from_128xn(self, signal_128xn):
        signal_128xn = np.asarray(signal_128xn)
        if signal_128xn.shape[0] != N_CH:
            raise ValueError(f"Expected {N_CH} channels, received {signal_128xn.shape[0]}")
        if self.channel_axis == 0:
            if self.array.shape != signal_128xn.shape:
                raise ValueError(f"Shape mismatch: MAT trial {self.array.shape}, new {signal_128xn.shape}")
            self.array[...] = signal_128xn
        else:
            if self.array.shape != signal_128xn.T.shape:
                raise ValueError(f"Shape mismatch: MAT trial {self.array.shape}, new {signal_128xn.T.shape}")
            self.array[...] = signal_128xn.T


def is_emg_container(obj, n_channels=N_CH):
    """
    Identify the EMG struct using its expected fields and channel labels.

    The expected container has at least the fields ``fs``, ``labels`` and
    ``raw``. Labels should contain 128 entries with a Matrix/Channel pattern.
    """
    if not (
        hasattr(obj, "_fieldnames")
        and {"fs", "labels", "raw"}.issubset(set(obj._fieldnames))
    ):
        return False

    labels = getattr(obj, "labels", None)
    if labels is None:
        return False

    labels = np.asarray(labels).ravel()
    if labels.shape[0] != n_channels:
        return False

    sample = " ".join([str(x) for x in labels[:10]])
    return ("Matrix" in sample) or bool(
        re.search(r"Matrix\s+\d+\s*-\s*Channel\s+\d+", sample)
    )


def find_emg_container_anywhere(mat_dict):
    """
    Search recursively for the EMG struct inside a dict returned by loadmat.

    Returns
    -------
    root_key : str | None
        Top-level key where the container was found.
    container_obj : object | None
        EMG struct object.
    found_path : str | None
        Human-readable path to the struct inside the MAT file.
    """
    target = {"fs", "labels", "raw"}

    def walk(obj, path=""):
        if hasattr(obj, "_fieldnames"):
            fields = set(obj._fieldnames)
            if target.issubset(fields) and is_emg_container(obj):
                return obj, path

            for field in obj._fieldnames:
                child = getattr(obj, field)
                child_path = path + ("." if path else "") + field
                found, found_path = walk(child, child_path)
                if found is not None:
                    return found, found_path

        if isinstance(obj, (list, tuple, np.ndarray)):
            arr = np.asarray(obj, dtype=object).ravel()
            for idx, item in enumerate(arr):
                found, found_path = walk(item, f"{path}[{idx}]")
                if found is not None:
                    return found, found_path

        return None, None

    for key, value in mat_dict.items():
        found, found_path = walk(value, key)
        if found is not None:
            return key, found, found_path

    return None, None, None


def load_subject_mat(path):
    """Load a .mat file and remove scipy internal metadata keys."""
    mat = loadmat(path, struct_as_record=False, squeeze_me=True)
    return {key: value for key, value in mat.items() if not key.startswith("__")}


def list_struct_fields(struct):
    """Return scipy MAT struct fields, or an empty list."""
    return getattr(struct, "_fieldnames", []) or []


def get_attr_safe(obj, name):
    """Return ``obj.name`` if present, otherwise None."""
    return getattr(obj, name) if hasattr(obj, name) else None


def ensure_128xN(signal, n_channels=N_CH):
    """Return an EMG array as shape (128, N), or None if it cannot be coerced."""
    signal = np.asarray(signal)
    if signal.ndim != 2:
        return None
    if signal.shape[0] == n_channels:
        return signal
    if signal.shape[1] == n_channels:
        return signal.T
    return None


def matrix_channel_axis(signal, n_channels=N_CH):
    """Return channel axis for a numeric EMG matrix, or None."""
    signal = np.asarray(signal)
    if signal.ndim != 2 or not np.issubdtype(signal.dtype, np.number):
        return None
    if signal.shape[0] == n_channels:
        return 0
    if signal.shape[1] == n_channels:
        return 1
    return None


def extract_trials_from_raw(raw, n_channels=N_CH):
    """
    Extract trials from common MAT ``raw`` layouts.

    Supported layouts:
    - Direct matrix with shape (128, N) or (N, 128).
    - Cell/list/array where each element is a trial.
    - Struct with movement/trial fields containing EMG arrays.
    """
    trials = []

    signal = ensure_128xN(raw, n_channels=n_channels)
    if signal is not None:
        return [("raw", signal)]

    if isinstance(raw, (list, tuple, np.ndarray)):
        arr = np.asarray(raw, dtype=object)
        for idx, item in enumerate(arr.ravel()):
            trial_signal = ensure_128xN(item, n_channels=n_channels)
            if trial_signal is None and hasattr(item, "_fieldnames"):
                for candidate in ["data", "emg", "raw", "X", "signals"]:
                    trial_signal = ensure_128xN(
                        get_attr_safe(item, candidate),
                        n_channels=n_channels,
                    )
                    if trial_signal is not None:
                        break
            if trial_signal is not None:
                trials.append((f"trial_{idx:03d}", trial_signal))
        if trials:
            return trials

    if hasattr(raw, "_fieldnames"):
        fields = list_struct_fields(raw)
        for candidate in ["data", "emg", "raw", "X", "signals"]:
            trial_signal = ensure_128xN(
                get_attr_safe(raw, candidate),
                n_channels=n_channels,
            )
            if trial_signal is not None:
                return [(candidate, trial_signal)]

        for field in fields:
            item = get_attr_safe(raw, field)
            trial_signal = ensure_128xN(item, n_channels=n_channels)
            if trial_signal is None and hasattr(item, "_fieldnames"):
                for candidate in ["data", "emg", "raw", "X"]:
                    trial_signal = ensure_128xN(
                        get_attr_safe(item, candidate),
                        n_channels=n_channels,
                    )
                    if trial_signal is not None:
                        break
            if trial_signal is not None:
                trials.append((field, trial_signal))

    return trials


def collect_trial_refs_from_raw(raw, prefix="raw", n_channels=N_CH):
    """Collect mutable trial references from common MAT raw layouts."""
    trials = []
    seen = set()

    def add_trial(name, array, channel_axis, path):
        label = name or f"trial_{len(trials):03d}"
        trials.append(EMGTrialRef(label, array, channel_axis, path))

    def walk(value, name, path):
        channel_axis = matrix_channel_axis(value, n_channels=n_channels)
        if channel_axis is not None:
            add_trial(name, value, channel_axis, path)
            return

        value_id = id(value)
        if value_id in seen:
            return
        seen.add(value_id)

        if hasattr(value, "_fieldnames"):
            for field in list_struct_fields(value):
                child = get_attr_safe(value, field)
                child_name = field if name == prefix else f"{name}.{field}"
                walk(child, child_name, f"{path}.{field}")
            return

        if isinstance(value, (list, tuple)):
            for idx, child in enumerate(value):
                walk(child, f"{name}_{idx + 1:03d}", f"{path}[{idx}]")
            return

        if isinstance(value, np.ndarray) and value.dtype == object:
            for idx, child in enumerate(value.ravel()):
                walk(child, f"{name}_{idx + 1:03d}", f"{path}[{idx}]")

    walk(raw, prefix, prefix)
    return trials


def load_emg_mat_for_edit(path, n_channels=N_CH):
    """Load a MAT file and return its EMG container plus mutable trial refs."""
    mat = loadmat(path, struct_as_record=False, squeeze_me=True)
    _root_key, container, container_path = find_emg_container_anywhere(mat)
    if container is None:
        raise ValueError("No encontre una estructura EMG con campos fs, labels y raw.")

    raw = get_attr_safe(container, "raw")
    trials = collect_trial_refs_from_raw(raw, prefix="raw", n_channels=n_channels)
    if not trials:
        raise ValueError(f"No encontre movimientos con una dimension de {n_channels} canales.")

    fs = get_attr_safe(container, "fs")
    fs_arr = np.asarray(fs).ravel() if fs is not None else np.asarray([])
    fs_value = float(fs_arr[0]) if fs_arr.size and np.isfinite(float(fs_arr[0])) else None
    return mat, container, container_path, fs_value, trials


def save_emg_mat(path, mat, do_compression=True):
    """Save a loaded MAT dictionary."""
    path = Path(path)
    savemat(str(path), mat, do_compression=do_compression, long_field_names=True)
