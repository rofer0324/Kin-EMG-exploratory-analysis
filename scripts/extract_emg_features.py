"""Extract EMG features from subject .mat files and save them as CSV."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.emg_features import DEFAULT_FEATURES, extract_emg_features


N_CHANNELS = 128


CSV_FIELDS = [
    "subject",
    "subject_path",
    "container_path",
    "movement",
    "channel",
    "rms",
    "mav",
    "zc",
    "fft_dominant_frequency",
    "fft_mean_frequency",
    "fft_median_frequency",
    "fft_total_power",
]


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def coerce_fs(fs_value: Any) -> float | None:
    fs_arr = np.asarray(fs_value).ravel() if fs_value is not None else np.asarray([])
    if fs_arr.size == 0:
        return None
    try:
        fs = float(fs_arr[0])
    except (TypeError, ValueError):
        return None
    return fs if np.isfinite(fs) and fs > 0 else None


def discover_mat_files(data_dir: Path) -> list[Path]:
    return sorted(path for path in data_dir.glob("*.mat") if path.is_file())


def progress_bar(done: int, total: int, label: str = "", width: int = 32) -> str:
    if total <= 0:
        return ""
    fraction = done / total
    filled = int(round(width * fraction))
    bar = "#" * filled + "-" * (width - filled)
    percent = fraction * 100.0
    suffix = f" | {label}" if label else ""
    return f"[{bar}] {done}/{total} ({percent:5.1f}%){suffix}"


def print_progress(done: int, total: int, label: str = "") -> None:
    ending = "\n" if done >= total else ""
    print("\r" + progress_bar(done, total, label=label), end=ending, flush=True)


def parse_feature_list(text: str) -> tuple[str, ...]:
    features = tuple(item.strip().lower() for item in text.split(",") if item.strip())
    return features or DEFAULT_FEATURES


def feature_value(features: dict[str, np.ndarray], name: str, channel_idx: int) -> str:
    if name not in features:
        return ""
    value = np.asarray(features[name]).ravel()[channel_idx]
    if np.issubdtype(np.asarray(value).dtype, np.integer):
        return str(int(value))
    return f"{float(value):.10g}"


def analyze_subject(
    path: Path,
    requested_features: tuple[str, ...],
    zc_threshold: float,
    apply_filter: bool,
    filter_low: float,
    filter_high: float,
    filter_order: int,
    powerline_hz: float,
    notch_q: float,
) -> list[dict[str, str | int]]:
    from utils.emg_filters import preprocess_emg
    from utils.load_mat import (extract_trials_from_raw, find_emg_container_anywhere, get_attr_safe, load_subject_mat,
    )

    mat = load_subject_mat(path)
    _root_key, container, container_path = find_emg_container_anywhere(mat)
    if container is None:
        raise ValueError("No encontre una estructura EMG con campos fs, labels y raw.")

    fs = coerce_fs(get_attr_safe(container, "fs"))
    if ("fft" in requested_features or apply_filter) and fs is None:
        raise ValueError("El archivo no tiene una frecuencia de muestreo fs valida.")

    trials = extract_trials_from_raw(get_attr_safe(container, "raw"), n_channels=N_CHANNELS)
    if not trials:
        raise ValueError(f"No encontre movimientos con una dimension de {N_CHANNELS} canales.")

    rows: list[dict[str, str | int]] = []
    for movement_name, signal in trials:
        feature_signal = signal
        if apply_filter:
            feature_signal = preprocess_emg(
                signal,
                fs=fs,
                low=filter_low,
                high=filter_high,
                order=filter_order,
                powerline_hz=powerline_hz,
                notch_q=notch_q,
            )

        features = extract_emg_features(
            feature_signal,
            fs=fs,
            features=requested_features,
            axis=1,
            zc_threshold=zc_threshold,
        )
        for channel_idx in range(signal.shape[0]):
            row: dict[str, str | int] = {
                "subject": path.name,
                "subject_path": display_path(path),
                "container_path": container_path or "",
                "movement": movement_name,
                "channel": channel_idx + 1,
            }
            for field in CSV_FIELDS[5:]:
                row[field] = feature_value(features, field, channel_idx)
            rows.append(row)

    return rows


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extrae features EMG por canal: RMS, MAV, ZC y resumen FFT."
    )
    parser.add_argument(
        "--mat",
        type=Path,
        default=None,
        help="Archivo .mat individual. Si se omite, se usa --data-dir.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data") / "test",
        help=(
            "Carpeta con todos los archivos .mat. El script procesa todos los .mat "
            "de esa carpeta y genera un solo CSV. Por defecto: data/test."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results") / "emg_features.csv",
        help="Ruta del CSV de salida. Por defecto: results/emg_features.csv.",
    )
    parser.add_argument(
        "--features",
        default=",".join(DEFAULT_FEATURES),
        help="Features separadas por coma. Opciones: rms,mav,zc,fft.",
    )
    parser.add_argument(
        "--zc-threshold",
        type=float,
        default=0.0,
        help="Umbral minimo de amplitud para contar cruces por cero.",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="No aplicar filtrado EMG antes de extraer features.",
    )
    parser.add_argument(
        "--filter-low",
        type=float,
        default=20.0,
        help="Frecuencia baja del band-pass en Hz. Por defecto: 20.",
    )
    parser.add_argument(
        "--filter-high",
        type=float,
        default=300.0,
        help="Frecuencia alta del band-pass en Hz. Por defecto: 300.",
    )
    parser.add_argument(
        "--filter-order",
        type=int,
        default=2,
        help="Orden del filtro Butterworth band-pass. Por defecto: 2.",
    )
    parser.add_argument(
        "--powerline-hz",
        type=float,
        default=60.0,
        help="Frecuencia del notch para ruido de linea en Hz. Por defecto: 60.",
    )
    parser.add_argument(
        "--notch-q",
        type=float,
        default=30.0,
        help="Factor Q del filtro notch. Por defecto: 30.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    requested_features = parse_feature_list(args.features)

    if args.mat is not None:
        mat_path = args.mat.expanduser()
        mat_paths = [mat_path if mat_path.is_absolute() else REPO_ROOT / mat_path]
    else:
        data_dir = args.data_dir.expanduser()
        if not data_dir.is_absolute():
            data_dir = REPO_ROOT / data_dir
        mat_paths = discover_mat_files(data_dir)

    output_path = args.output.expanduser()
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path

    if not mat_paths:
        print("Error: No encontre archivos .mat para analizar.")
        return 1

    print(f"Procesando {len(mat_paths)} archivo(s) .mat...")
    if args.no_filter:
        print("Filtrado EMG: desactivado")
    else:
        print(
            "Filtrado EMG: "
            f"DC offset + band-pass {args.filter_low:g}-{args.filter_high:g} Hz "
            f"(orden {args.filter_order}) + notch {args.powerline_hz:g} Hz "
            f"(Q={args.notch_q:g})"
        )
    print_progress(0, len(mat_paths), label="iniciando")

    all_rows: list[dict[str, str | int]] = []
    had_errors = False
    for index, path in enumerate(mat_paths, start=1):
        try:
            rows = analyze_subject(
                path,
                requested_features,
                args.zc_threshold,
                apply_filter=not args.no_filter,
                filter_low=args.filter_low,
                filter_high=args.filter_high,
                filter_order=args.filter_order,
                powerline_hz=args.powerline_hz,
                notch_q=args.notch_q,
            )
        except Exception as exc:
            had_errors = True
            print_progress(index, len(mat_paths), label=f"{path.name}: ERROR")
            if index < len(mat_paths):
                print()
            print(f"{path.name}: ERROR | {exc}")
            continue

        all_rows.extend(rows)
        print_progress(index, len(mat_paths), label=f"{path.name}: {len(rows)} filas")

    if not all_rows:
        print("Error: No se pudo generar el CSV porque ningun sujeto fue analizado correctamente.")
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"CSV guardado en: {output_path}")
    return 1 if had_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
