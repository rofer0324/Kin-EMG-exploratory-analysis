"""Count EMG channels that are zero from start to finish.

The script scans subject .mat files, detects the EMG container, summarizes
zeroed channels by movement and by subject, and writes the same results to CSV.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

N_CHANNELS = 128

CSV_FIELDS = [
    "subject",
    "subject_path",
    "container_path",
    "summary_level",
    "movement",
    "n_movements",
    "n_channels",
    "n_samples",
    "n_signals_possible",
    "n_signals_zeroed",
    "percent_zeroed",
    "n_unique_zeroed_channels",
    "zeroed_channels",
]


def format_channels(channels: list[int]) -> str:
    # Return 1-based channel numbers as a compact comma-separated string.
    return ",".join(str(channel) for channel in channels)


def percent(part: int, whole: int) -> float:
    # Return percentage, protecting against empty denominators.
    return (part / whole * 100.0) if whole else 0.0


def zeroed_channels(signal: Any, atol: float) -> list[int]:
    # Return 1-based indices for channels whose full trace is zero.
    import numpy as np

    is_zero = np.isclose(signal, 0, rtol=0, atol=atol)
    channel_is_zero = np.all(is_zero, axis=1)
    return [idx + 1 for idx, value in enumerate(channel_is_zero) if bool(value)]


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def analyze_subject(path: Path, atol: float) -> tuple[list[dict[str, Any]], list[str]]:
    # Analyze one subject .mat file and return CSV rows plus console lines.
    from utils.load_mat import (
        extract_trials_from_raw,
        find_emg_container_anywhere,
        get_attr_safe,
        load_subject_mat,
    )

    mat = load_subject_mat(path)
    _root_key, container, container_path = find_emg_container_anywhere(mat)
    if container is None:
        raise ValueError("No encontre una estructura EMG con campos fs, labels y raw.")

    trials = extract_trials_from_raw(get_attr_safe(container, "raw"), n_channels=N_CHANNELS)
    if not trials:
        raise ValueError("No encontre movimientos con una dimension de 128 canales.")

    rows: list[dict[str, Any]] = []
    lines = [path.name]
    total_zeroed = 0
    unique_zeroed: set[int] = set()

    for movement_name, signal in trials:
        channels = zeroed_channels(signal, atol=atol)
        n_zeroed = len(channels)
        n_samples = int(signal.shape[1])
        total_zeroed += n_zeroed
        unique_zeroed.update(channels)

        movement_percent = percent(n_zeroed, N_CHANNELS)
        channels_text = format_channels(channels)
        lines.append(
            f"  {movement_name}: {n_zeroed} / {N_CHANNELS} = "
            f"{movement_percent:.2f}% | canales: {channels_text or '-'}"
        )
        rows.append(
            {
                "subject": path.name,
                "subject_path": display_path(path),
                "container_path": container_path,
                "summary_level": "movement",
                "movement": movement_name,
                "n_movements": 1,
                "n_channels": N_CHANNELS,
                "n_samples": n_samples,
                "n_signals_possible": N_CHANNELS,
                "n_signals_zeroed": n_zeroed,
                "percent_zeroed": f"{movement_percent:.2f}",
                "n_unique_zeroed_channels": n_zeroed,
                "zeroed_channels": channels_text,
            }
        )

    n_movements = len(trials)
    subject_possible = n_movements * N_CHANNELS
    subject_percent = percent(total_zeroed, subject_possible)
    unique_channels = sorted(unique_zeroed)
    unique_channels_text = format_channels(unique_channels)

    lines.append(
        f"  SUJETO: {total_zeroed} / {subject_possible} = "
        f"{subject_percent:.2f}% | canales unicos: {unique_channels_text or '-'}"
    )
    rows.append(
        {
            "subject": path.name,
            "subject_path": display_path(path),
            "container_path": container_path,
            "summary_level": "subject",
            "movement": "",
            "n_movements": n_movements,
            "n_channels": N_CHANNELS,
            "n_samples": "",
            "n_signals_possible": subject_possible,
            "n_signals_zeroed": total_zeroed,
            "percent_zeroed": f"{subject_percent:.2f}",
            "n_unique_zeroed_channels": len(unique_channels),
            "zeroed_channels": unique_channels_text,
        }
    )

    return rows, lines


def discover_mat_files(data_dir: Path) -> list[Path]:
    # Find only subject .mat files directly inside the default data directory.
    return sorted(path for path in data_dir.glob("*.mat") if path.is_file())


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cuenta canales EMG completamente en cero por movimiento y por sujeto, "
            "e imprime/guarda un resumen CSV."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        # Change the path if necessary
        default=Path("data") / "test",
        help="Carpeta con archivos .mat de sujetos. Por defecto: data/test.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results") / "zeroed_emg_channels_summary.csv",
        help="Ruta del CSV de salida. Por defecto: results/zeroed_emg_channels_summary.csv.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    data_dir = args.data_dir.expanduser()
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir

    mat_paths = discover_mat_files(data_dir)

    output_path = args.output.expanduser()
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path

    if not mat_paths:
        print(f"Error: No encontre archivos .mat para analizar en: {data_dir}")
        return 1

    all_rows: list[dict[str, Any]] = []
    had_errors = False
    for path in mat_paths:
        try:
            rows, lines = analyze_subject(path, atol=0.0)
        except Exception as exc:
            had_errors = True
            print(f"{path.name}: ERROR | {exc}")
            continue

        all_rows.extend(rows)
        print("\n".join(lines))
        print()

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
