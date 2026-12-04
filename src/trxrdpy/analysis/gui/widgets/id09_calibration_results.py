"""Interactive ID09 motor-scan plots reconstructed from saved XY patterns."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from trxrdpy.analysis.ESRF_ID09.calibration import load_results
from trxrdpy.analysis.common.azimint_utils import evenly_spaced_subset
from trxrdpy.analysis.common.plot_utils import PlotStyle, _make_legend_clickable


class ID09CalibrationResultsDialog(QDialog):
    """Show either the 1D comparison or the absolute differential response."""

    def __init__(self, output_dir: str | Path, parent=None, *, mode="patterns",
                 max_curves=None, save_format="png", save_dpi=300):
        super().__init__(parent)
        if mode not in {"patterns", "response"}:
            raise ValueError("mode must be patterns or response")
        if max_curves is not None and max_curves < 1:
            raise ValueError("Max curves must be at least one")
        self.output = Path(output_dir)
        self.metadata, self._data = load_results(self.output)
        self.mode = mode
        self.max_curves = max_curves
        self.save_format = save_format
        self.save_dpi = save_dpi
        self.motor = str(self.metadata["motor"])
        self.setWindowTitle(f"ID09 calibration · {self.motor} · scan {self.metadata['scan']}")
        self.resize(1020, 750)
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
        self.save_button = QPushButton("Save this figure…")
        self.save_button.clicked.connect(self._save_figure)
        header.addWidget(self.save_button)
        layout.addLayout(header)
        self.figure = Figure(figsize=(9, 7), facecolor="white", layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas)
        self._draw_sector(0)

    def _draw_sector(self, index: int):
        if index < 0:
            return
        self.figure.clear()
        data = self._data[index]
        if self.mode == "patterns":
            self._draw_patterns(data)
        else:
            self._draw_response(data)
        self.canvas.draw()

    def _draw_patterns(self, data):
        q = data["q"]
        positions = data["positions"]
        all_indices = list(range(len(positions)))
        selected = evenly_spaced_subset(
            all_indices, None if self.max_curves is None else max(self.max_curves - 1, 0))
        ax_top, ax_bottom = self.figure.subplots(
            2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        ax_top.set_title(f"{self.motor} scan · 1D patterns and differences",
                         fontsize=PlotStyle.title_fontsize)
        ref_line = ax_top.plot(q, data["reference"], color="black", linewidth=2.5,
                               label="Reference")[0]
        artists = {"Reference": [ref_line]}
        colors = colormaps["jet"](np.linspace(0, 1, max(len(selected), 1)))
        for point, color in zip(selected, colors):
            label = f"{self.motor} = {positions[point]:.4g} (point {point})"
            top = ax_top.plot(q, data["absolute"][point], color=color, lw=1.5,
                              label=label)[0]
            bottom = ax_bottom.plot(q, data["differences"][point], color=color,
                                    lw=1.2)[0]
            artists[label] = [top, bottom]
        ax_bottom.axhline(0, color="black", lw=1, alpha=0.7)
        for ax in (ax_top, ax_bottom):
            for bounds in (data["q_range"],):
                ax.axvline(bounds[0], color="orange", linestyle="--", linewidth=1.5)
                ax.axvline(bounds[1], color="orange", linestyle="--", linewidth=1.5)
            for bounds in data["background_windows"]:
                ax.axvline(bounds[0], color="black", linestyle=":", linewidth=1)
                ax.axvline(bounds[1], color="black", linestyle=":", linewidth=1)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=PlotStyle.overall_fontsize)
        unit = "normalized intensity" if self.metadata["normalize"] else "intensity"
        ax_top.set_ylabel(f"{unit.capitalize()} [a.u.]", fontsize=PlotStyle.label_fontsize)
        ax_bottom.set_ylabel(r"$\Delta$I [a.u.]", fontsize=PlotStyle.label_fontsize)
        ax_bottom.set_xlabel(r"q [Å$^{-1}$]", fontsize=PlotStyle.label_fontsize)
        legend = ax_top.legend(loc="upper left", bbox_to_anchor=(1.01, 1),
                               framealpha=1, fontsize=PlotStyle.overall_fontsize - 3)
        _make_legend_clickable(ax_top, legend=legend, label_to_artists=artists)

    def _draw_response(self, data):
        ax = self.figure.subplots()
        positions = data["positions"]
        signal = ax.plot(positions, data["signal_integral"], "o-", color="blue",
                         lw=1.8, markersize=5, label="Signal")[0]
        background = ax.plot(positions, data["background_integral"], "o-",
                             color="gray", lw=1.8, markersize=5,
                             label="Background noise")[0]
        ax.set_title(f"{self.motor} scan · absolute differential response",
                     fontsize=PlotStyle.title_fontsize)
        ax.set_xlabel(self.motor, fontsize=PlotStyle.label_fontsize)
        ax.set_ylabel(r"$\int$|∆I|dq [a.u.]", fontsize=PlotStyle.label_fontsize)
        ax.tick_params(labelsize=PlotStyle.overall_fontsize)
        ax.grid(alpha=0.3)
        legend = ax.legend(framealpha=1, fontsize=PlotStyle.overall_fontsize)
        _make_legend_clickable(ax, legend=legend,
                               label_to_artists={"Signal": [signal],
                                                 "Background noise": [background]})

    def _save_figure(self):
        window = self._data[self.sector.currentIndex()]["azimuthal_window"]
        stem = f"{self.motor}_{self.metadata['scan']}_{int(window[0])}_{int(window[1])}_{self.mode}"
        destination = self.output / "figures" / f"{stem}.{self.save_format}"
        destination.parent.mkdir(exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save calibration figure", str(destination),
            "Figures (*.png *.pdf *.svg)")
        if path:
            self.figure.savefig(path, dpi=self.save_dpi)
