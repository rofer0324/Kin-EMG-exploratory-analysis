"""GUI para inspeccionar senales EMG en archivos .mat y anular canales malos.

El script busca automaticamente una estructura EMG con campos `fs`, `labels` y
`raw`, visualiza los movimientos en bloques de 32 canales y guarda los cambios
de vuelta en el .mat con compresion activa.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from scipy.io import loadmat, savemat


N_CHANNELS = 128
CHANNEL_BLOCK_SIZE = 32
MAX_POINTS_PER_TRACE = 3500
TRACE_COLORMAP = "tab20"


@dataclass
class TrialRef:
    """Referencia mutable a un movimiento EMG dentro del .mat cargado."""

    name: str
    array: np.ndarray
    channel_axis: int
    path: str

    @property
    def n_samples(self) -> int:
        return int(self.array.shape[1 - self.channel_axis])

    def channel_trace(self, channel_index: int) -> np.ndarray:
        if self.channel_axis == 0:
            return np.asarray(self.array[channel_index, :], dtype=float).ravel()
        return np.asarray(self.array[:, channel_index], dtype=float).ravel()

    def zero_channels(self, channel_indices: list[int]) -> None:
        if self.channel_axis == 0:
            self.array[channel_indices, :] = 0
        else:
            self.array[:, channel_indices] = 0


def is_struct(obj: Any) -> bool:
    return hasattr(obj, "_fieldnames")


def field_names(obj: Any) -> list[str]:
    return list(getattr(obj, "_fieldnames", []) or [])


def get_field(obj: Any, name: str) -> Any:
    return getattr(obj, name) if hasattr(obj, name) else None


def coerce_labels(labels: Any) -> list[str]:
    if labels is None:
        return [f"Canal {idx:03d}" for idx in range(1, N_CHANNELS + 1)]

    values = np.asarray(labels, dtype=object).ravel()
    if len(values) != N_CHANNELS:
        return [f"Canal {idx:03d}" for idx in range(1, N_CHANNELS + 1)]

    clean: list[str] = []
    for idx, value in enumerate(values, start=1):
        text = str(value).strip()
        if text.startswith("[") and text.endswith("]"):
            text = text.strip("[]").replace("'", "").replace('"', "")
        clean.append(text or f"Canal {idx:03d}")
    return clean


def coerce_fs(fs: Any) -> float | None:
    if fs is None:
        return None
    arr = np.asarray(fs).ravel()
    if arr.size == 0:
        return None
    try:
        value = float(arr[0])
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def matrix_channel_axis(obj: Any) -> int | None:
    """Devuelve el eje de canales si `obj` es una matriz EMG 128 x N o N x 128."""

    if not isinstance(obj, np.ndarray):
        return None
    if obj.ndim != 2:
        return None
    if not np.issubdtype(obj.dtype, np.number):
        return None
    if obj.shape[0] == N_CHANNELS:
        return 0
    if obj.shape[1] == N_CHANNELS:
        return 1
    return None


def looks_like_emg_container(obj: Any) -> bool:
    """Identifica el contenedor EMG principal esperado en los archivos del proyecto."""

    if not is_struct(obj):
        return False

    names = set(field_names(obj))
    if not {"fs", "labels", "raw"}.issubset(names):
        return False

    labels = np.asarray(get_field(obj, "labels"), dtype=object).ravel()
    if len(labels) == N_CHANNELS:
        return True

    return bool(collect_trials(get_field(obj, "raw"), prefix="raw", limit=1))


def find_emg_container(mat: dict[str, Any]) -> tuple[str, Any]:
    """Busca recursivamente el contenedor EMG dentro del diccionario de `loadmat`."""

    def walk(obj: Any, path: str, seen: set[int]) -> tuple[str, Any] | None:
        obj_id = id(obj)
        if obj_id in seen:
            return None
        seen.add(obj_id)

        if looks_like_emg_container(obj):
            return path, obj

        if is_struct(obj):
            for name in field_names(obj):
                found = walk(get_field(obj, name), f"{path}.{name}", seen)
                if found is not None:
                    return found

        if isinstance(obj, np.ndarray) and obj.dtype == object:
            for idx, item in enumerate(obj.ravel()):
                found = walk(item, f"{path}[{idx}]", seen)
                if found is not None:
                    return found

        return None

    for key, value in mat.items():
        if key.startswith("__"):
            continue
        found = walk(value, key, set())
        if found is not None:
            return found

    raise ValueError("No encontre una estructura EMG con campos fs, labels y raw.")


def collect_trials(obj: Any, prefix: str, limit: int | None = None) -> list[TrialRef]:
    """Extrae movimientos EMG desde layouts comunes: campos struct, celdas o listas."""

    trials: list[TrialRef] = []
    seen: set[int] = set()

    def add_trial(name: str, array: np.ndarray, channel_axis: int, path: str) -> None:
        if limit is not None and len(trials) >= limit:
            return
        label = name or f"movimiento_{len(trials) + 1:02d}"
        trials.append(TrialRef(label, array, channel_axis, path))

    def walk(value: Any, name: str, path: str) -> None:
        if limit is not None and len(trials) >= limit:
            return

        channel_axis = matrix_channel_axis(value)
        if channel_axis is not None:
            add_trial(name, value, channel_axis, path)
            return

        value_id = id(value)
        if value_id in seen:
            return
        seen.add(value_id)

        if is_struct(value):
            for field in field_names(value):
                child = get_field(value, field)
                child_name = field if name == prefix else f"{name}.{field}"
                walk(child, child_name, f"{path}.{field}")
            return

        if isinstance(value, (list, tuple)):
            for idx, child in enumerate(value):
                walk(child, f"{name}_{idx + 1:02d}", f"{path}[{idx}]")
            return

        if isinstance(value, np.ndarray) and value.dtype == object:
            for idx, child in enumerate(value.ravel()):
                walk(child, f"{name}_{idx + 1:02d}", f"{path}[{idx}]")

    walk(obj, prefix, prefix)
    return trials


def parse_channel_list(text: str) -> list[int]:
    channels: set[int] = set()
    normalized = text.replace(";", ",").replace(" ", ",")
    for token in [part.strip() for part in normalized.split(",") if part.strip()]:
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                start, end = end, start
            channels.update(range(start, end + 1))
        else:
            channels.add(int(token))

    invalid = [channel for channel in channels if channel < 1 or channel > N_CHANNELS]
    if invalid:
        raise ValueError(f"Canales fuera de rango 1-{N_CHANNELS}: {invalid}")

    return [channel - 1 for channel in sorted(channels)]


def downsample_trace(trace: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reduce puntos solo para graficar; no modifica los datos originales."""

    n_samples = len(trace)
    if n_samples <= MAX_POINTS_PER_TRACE:
        return np.arange(n_samples), trace

    step = int(np.ceil(n_samples / MAX_POINTS_PER_TRACE))
    indices = np.arange(0, n_samples, step)
    return indices, trace[indices]


def atomic_save_mat(path: Path, mat: dict[str, Any]) -> None:
    """Guarda primero en un temporal comprimido y luego reemplaza el .mat original."""

    tmp_path = path.with_name(f"{path.stem}.tmp{path.suffix}")
    try:
        savemat(str(tmp_path), mat, do_compression=True, long_field_names=True)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


class EMGSignalInspector(tk.Tk):
    def __init__(self, initial_mat: Path | None = None, data_dir: Path | None = None) -> None:
        super().__init__()
        self.title("Inspector EMG .mat")
        self.geometry("1280x860")

        self.data_dir = data_dir or Path("data") / "processed_data"
        self.mat_path: Path | None = initial_mat
        self.mat: dict[str, Any] | None = None
        self.container_path: str = ""
        self.container: Any = None
        self.fs: float | None = None
        self.labels: list[str] = [f"Canal {idx:03d}" for idx in range(1, N_CHANNELS + 1)]
        self.trials: list[TrialRef] = []

        self.mat_path_var = tk.StringVar(value=str(initial_mat or ""))
        self.trial_var = tk.StringVar()
        self.block_var = tk.IntVar(value=0)
        self.channels_var = tk.StringVar()
        self.apply_all_var = tk.BooleanVar(value=False)
        self.backup_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Selecciona un archivo .mat para empezar.")
        self.info_var = tk.StringVar(value="")

        self._build_ui()
        if initial_mat is not None:
            self.load_current_file()

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Archivo .mat").grid(row=0, column=0, sticky="w")
        self.file_combo = ttk.Combobox(top, textvariable=self.mat_path_var, width=68)
        self.file_combo.grid(row=0, column=1, sticky="ew", padx=6)
        self.file_combo["values"] = [str(path) for path in sorted(self.data_dir.glob("*.mat"))]

        ttk.Button(top, text="Buscar", command=self.browse_file).grid(row=0, column=2, padx=2)
        ttk.Button(top, text="Cargar", command=self.load_current_file).grid(row=0, column=3, padx=2)
        ttk.Button(top, text="Actualizar", command=self.reload_file).grid(row=0, column=4, padx=2)
        top.columnconfigure(1, weight=1)

        controls = ttk.Frame(self, padding=(8, 0, 8, 8))
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls, text="Movimiento").grid(row=0, column=0, sticky="w")
        self.trial_combo = ttk.Combobox(controls, textvariable=self.trial_var, width=34, state="readonly")
        self.trial_combo.grid(row=0, column=1, sticky="w", padx=6)
        self.trial_combo.bind("<<ComboboxSelected>>", lambda _event: self.plot_current_selection())

        ttk.Label(controls, text="Bloque").grid(row=0, column=2, sticky="w", padx=(18, 0))
        self.block_combo = ttk.Combobox(
            controls,
            state="readonly",
            width=18,
            values=[
                "1-32",
                "33-64",
                "65-96",
                "97-128",
            ],
        )
        self.block_combo.current(0)
        self.block_combo.grid(row=0, column=3, sticky="w", padx=6)
        self.block_combo.bind("<<ComboboxSelected>>", self.on_block_selected)

        ttk.Button(controls, text="<", width=3, command=self.previous_block).grid(row=0, column=4)
        ttk.Button(controls, text=">", width=3, command=self.next_block).grid(row=0, column=5, padx=(2, 10))

        ttk.Label(controls, text="Canales a cero").grid(row=1, column=0, sticky="w", pady=(8, 0))
        entry = ttk.Entry(controls, textvariable=self.channels_var, width=34)
        entry.grid(row=1, column=1, sticky="w", padx=6, pady=(8, 0))
        ttk.Label(controls, text="Ej: 1, 8, 12-16").grid(row=1, column=2, sticky="w", pady=(8, 0))

        ttk.Checkbutton(
            controls,
            text="Aplicar a todos los movimientos",
            variable=self.apply_all_var,
        ).grid(row=1, column=3, columnspan=3, sticky="w", padx=6, pady=(8, 0))

        ttk.Checkbutton(
            controls,
            text="Crear backup antes de guardar",
            variable=self.backup_var,
        ).grid(row=2, column=1, sticky="w", padx=6, pady=(8, 0))
        ttk.Button(controls, text="Aplicar ceros y guardar .mat", command=self.apply_zero_channels).grid(
            row=2, column=3, columnspan=2, sticky="w", padx=6, pady=(8, 0)
        )

        ttk.Label(self, textvariable=self.info_var, padding=(8, 0)).pack(side=tk.TOP, fill=tk.X)

        plot_frame = ttk.Frame(self, padding=8)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.figure = Figure(figsize=(12, 8), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.TOP, fill=tk.X)

        status = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor="w", padding=4)
        status.pack(side=tk.BOTTOM, fill=tk.X)

    def browse_file(self) -> None:
        initial_dir = self.data_dir if self.data_dir.exists() else Path.cwd()
        filename = filedialog.askopenfilename(
            title="Selecciona archivo .mat",
            initialdir=str(initial_dir),
            filetypes=[("MAT files", "*.mat"), ("All files", "*.*")],
        )
        if filename:
            self.mat_path_var.set(filename)
            self.load_current_file()

    def load_current_file(self) -> None:
        try:
            path = Path(self.mat_path_var.get()).expanduser()
            if not path.exists():
                raise FileNotFoundError(path)

            self.status_var.set(f"Cargando {path.name}...")
            self.update_idletasks()

            mat = loadmat(path, struct_as_record=False, squeeze_me=True)
            container_path, container = find_emg_container(mat)
            raw = get_field(container, "raw")
            trials = collect_trials(raw, prefix="raw")
            if not trials:
                raise ValueError("No encontre movimientos con una dimension de 128 canales.")

            self.mat_path = path
            self.mat = mat
            self.container_path = container_path
            self.container = container
            self.fs = coerce_fs(get_field(container, "fs"))
            self.labels = coerce_labels(get_field(container, "labels"))
            self.trials = trials

            self.trial_combo["values"] = [trial.name for trial in trials]
            if not self.trial_var.get() or self.trial_var.get() not in self.trial_combo["values"]:
                self.trial_var.set(trials[0].name)

            fs_text = f"{self.fs:g} Hz" if self.fs else "fs no disponible"
            self.info_var.set(
                f"Contenedor: {container_path} | Movimientos detectados: {len(trials)} | {fs_text}"
            )
            self.status_var.set(f"Archivo cargado: {path}")
            self.plot_current_selection()
        except Exception as exc:
            messagebox.showerror("Error al cargar", str(exc))
            self.status_var.set(f"Error: {exc}")

    def reload_file(self) -> None:
        selected_trial = self.trial_var.get()
        selected_block = self.block_var.get()
        self.load_current_file()
        if selected_trial in [trial.name for trial in self.trials]:
            self.trial_var.set(selected_trial)
        self.block_var.set(selected_block)
        self.block_combo.current(selected_block)
        self.plot_current_selection()

    def current_trial(self) -> TrialRef | None:
        selected = self.trial_var.get()
        for trial in self.trials:
            if trial.name == selected:
                return trial
        return self.trials[0] if self.trials else None

    def on_block_selected(self, _event: object | None = None) -> None:
        self.block_var.set(int(self.block_combo.current()))
        self.plot_current_selection()

    def previous_block(self) -> None:
        block = max(0, self.block_var.get() - 1)
        self.block_var.set(block)
        self.block_combo.current(block)
        self.plot_current_selection()

    def next_block(self) -> None:
        block = min((N_CHANNELS // CHANNEL_BLOCK_SIZE) - 1, self.block_var.get() + 1)
        self.block_var.set(block)
        self.block_combo.current(block)
        self.plot_current_selection()

    def plot_current_selection(self) -> None:
        """Dibuja el movimiento seleccionado en el bloque actual de 32 canales."""

        trial = self.current_trial()
        self.axes.clear()

        if trial is None:
            self.axes.set_title("Sin movimiento seleccionado")
            self.canvas.draw_idle()
            return

        start = self.block_var.get() * CHANNEL_BLOCK_SIZE
        stop = min(start + CHANNEL_BLOCK_SIZE, N_CHANNELS)
        channel_indices = list(range(start, stop))
        offsets = np.arange(len(channel_indices), 0, -1)
        colormap = colormaps[TRACE_COLORMAP]

        for plot_index, (offset, channel_index) in enumerate(zip(offsets, channel_indices)):
            trace = trial.channel_trace(channel_index)
            x_idx, y = downsample_trace(trace)
            # Cada canal se normaliza por separado para poder apilar 32 trazas.
            scale = np.nanpercentile(np.abs(y), 95)
            if not np.isfinite(scale) or scale == 0:
                scale = 1.0
            y_norm = (y / scale) * 0.35 + offset

            is_zero = np.allclose(trace, 0, equal_nan=False)
            color = "tab:red" if is_zero else colormap(plot_index % colormap.N)
            linewidth = 1.0 if is_zero else 0.7
            x = x_idx / self.fs if self.fs else x_idx
            self.axes.plot(x, y_norm, color=color, linewidth=linewidth)

        y_labels = [f"{idx + 1}: {self.labels[idx]}" for idx in channel_indices]
        self.axes.set_yticks(offsets)
        self.axes.set_yticklabels(y_labels, fontsize=7)
        self.axes.set_ylim(0, len(channel_indices) + 1)
        self.axes.set_xlabel("Tiempo (s)" if self.fs else "Muestras")
        self.axes.set_title(
            f"{trial.name} | canales {start + 1}-{stop} | muestras: {trial.n_samples}"
        )
        self.axes.grid(axis="x", alpha=0.25)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def apply_zero_channels(self) -> None:
        """Pone en cero los canales indicados y guarda el .mat comprimido."""

        if self.mat_path is None or self.mat is None:
            messagebox.showwarning("Sin archivo", "Carga un archivo .mat primero.")
            return

        try:
            channels = parse_channel_list(self.channels_var.get())
            if not channels:
                raise ValueError("Introduce al menos un canal.")
        except Exception as exc:
            messagebox.showerror("Canales invalidos", str(exc))
            return

        target_trials = self.trials if self.apply_all_var.get() else [self.current_trial()]
        target_trials = [trial for trial in target_trials if trial is not None]
        if not target_trials:
            messagebox.showwarning("Sin movimiento", "Selecciona un movimiento valido.")
            return

        channel_text = ", ".join(str(channel + 1) for channel in channels)
        movement_text = "todos los movimientos" if self.apply_all_var.get() else target_trials[0].name
        confirm = messagebox.askyesno(
            "Confirmar cambio",
            (
                f"Se pondran en cero los canales {channel_text} en {movement_text}.\n\n"
                "Este cambio se guardara dentro del archivo .mat seleccionado."
            ),
        )
        if not confirm:
            return

        try:
            if self.backup_var.get():
                stamp = time.strftime("%Y%m%d_%H%M%S")
                backup_path = self.mat_path.with_name(f"{self.mat_path.stem}_backup_{stamp}{self.mat_path.suffix}")
                shutil.copy2(self.mat_path, backup_path)
            else:
                backup_path = None

            for trial in target_trials:
                trial.zero_channels(channels)

            self.status_var.set("Guardando archivo .mat...")
            self.update_idletasks()
            atomic_save_mat(self.mat_path, self.mat)

            backup_msg = f" Backup: {backup_path.name}" if backup_path else ""
            self.status_var.set(
                f"Guardado. Canales {channel_text} en {len(target_trials)} movimiento(s).{backup_msg}"
            )
            messagebox.showinfo(
                "Listo",
                (
                    f"Cambio guardado en:\n{self.mat_path}\n\n"
                    "Pulsa Actualizar para recargar el archivo y verificar la senal."
                ),
            )
            self.plot_current_selection()
        except Exception as exc:
            messagebox.showerror("Error al guardar", str(exc))
            self.status_var.set(f"Error al guardar: {exc}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interfaz para revisar senales EMG y poner canales en cero dentro de archivos .mat."
    )
    parser.add_argument(
        "--mat",
        type=Path,
        default=None,
        help="Archivo .mat inicial, por ejemplo data/processed_data/S001.mat.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data") / "processed_data",
        help="Carpeta usada para llenar el selector de archivos .mat.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    app = EMGSignalInspector(initial_mat=args.mat, data_dir=args.data_dir)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
