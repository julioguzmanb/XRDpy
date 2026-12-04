"""Interactive, clickable-legend viewer for saved ID09 motor-scan results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QTabWidget, QVBoxLayout, QWidget

from trxrdpy.analysis.common.plot_utils import _make_legend_clickable


class ID09CalibrationResultsDialog(QDialog):
    """View absolute, differential, and response plots from one saved scan."""

    def __init__(self, output_dir: str | Path, parent=None):
        super().__init__(parent)
        output = Path(output_dir)
        metadata = json.loads((output / "metadata.json").read_text())
        self._data = []
        for name in metadata["interactive_data"]:
            path = output / Path(name).name
            with np.load(path, allow_pickle=False) as archive:
                self._data.append({key: np.asarray(archive[key]) for key in archive.files})
        if not self._data:
            raise ValueError("No interactive ID09 plot data were saved")
        self._motor = str(metadata["motor"])
        self._normalized = bool(metadata["normalize"])
        self.setWindowTitle(f"ID09 calibration · {self._motor} · scan {metadata['scan']}")
        self.resize(1060, 720)
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        header.addWidget(QLabel("Azimuthal window:"))
        self.sector = QComboBox()
        for index, data in enumerate(self._data):
            a0, a1 = data["azimuthal_window"]
            self.sector.addItem(f"{index + 1}: {a0:g}° to {a1:g}°")
        self.sector.currentIndexChanged.connect(self._draw_sector)
        header.addWidget(self.sector)
        header.addStretch()
        layout.addLayout(header)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self._draw_sector(0)

    def _new_plot(self, title: str):
        fig = Figure(figsize=(10.5, 6), facecolor="white", layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        ax = fig.subplots()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e9ef", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=13)
        ax.tick_params(labelsize=10)
        widget = QWidget()
        box = QVBoxLayout(widget)
        box.setContentsMargins(2, 2, 2, 2)
        box.addWidget(NavigationToolbar2QT(canvas, widget))
        box.addWidget(canvas)
        return fig, canvas, ax, widget

    def _shade_ranges(self, ax, data):
        ax.axvspan(*data["q_range"], color="#2563a6", alpha=0.12)
        for bounds in data["background_windows"]:
            ax.axvspan(*bounds, color="#687786", alpha=0.13)

    def _draw_sector(self, index: int):
        if index < 0:
            return
        self.tabs.clear()
        data = self._data[index]
        q = data["q"]
        positions = data["positions"]
        intensity_label = "Normalized intensity" if self._normalized else "Intensity"
        colors = colormaps["Blues"](np.linspace(0.35, 0.9, len(positions)))
        sector = data["azimuthal_window"]
        suffix = f"{sector[0]:g}° to {sector[1]:g}°"

        for tab_name, key, ylabel in (
            ("1D patterns", "absolute", intensity_label),
            ("Difference patterns", "differences", f"Difference in {intensity_label.lower()}"),
        ):
            fig, canvas, ax, widget = self._new_plot(f"{tab_name} · {suffix}")
            for position, curve, color in zip(positions, data[key], colors):
                ax.plot(q, curve, color=color, lw=1.35,
                        label=f"{self._motor} = {position:.4g}")
            if key == "absolute":
                ax.plot(q, data["reference"], color="#52606d", lw=1.8,
                        linestyle="--", label="Reference")
            else:
                ax.axhline(0, color="#52606d", lw=0.9)
            self._shade_ranges(ax, data)
            ax.set_xlabel("q (Å⁻¹)", fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                      ncol=4, fontsize=8, frameon=False)
            _make_legend_clickable(ax)
            canvas.draw()
            self.tabs.addTab(widget, tab_name)

        fig, canvas, ax, widget = self._new_plot(f"Absolute differential response · {suffix}")
        ax.plot(positions, data["signal_integral"], "o-", color="#2563a6",
                lw=2, markersize=4, label="Signal ∫ |ΔI(q)| dq")
        ax.plot(positions, data["background_integral"], "o--", color="#687786",
                lw=1.7, markersize=4, label="Background ∫ |ΔI(q)| dq")
        ax.fill_between(positions, 0, data["background_integral"],
                        color="#687786", alpha=0.08)
        ax.set_xlabel(self._motor, fontsize=11)
        ax.set_ylabel(f"Integrated absolute difference in {intensity_label.lower()}",
                      fontsize=11)
        ax.legend(frameon=False, fontsize=9)
        _make_legend_clickable(ax)
        canvas.draw()
        self.tabs.addTab(widget, "Motor response")
