"""MAT loading helpers for hdsEMG recordings. (at the moment)"""

import re

import numpy as np
from scipy.io import loadmat


N_CH = 128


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

