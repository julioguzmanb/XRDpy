"""
Calibration service for the analysis GUI.

This module contains backend-facing calibration helpers that do not construct
Qt widgets.
"""
from __future__ import annotations

try:
    from trxrdpy.analysis import calibration
except Exception:
    calibration = None


import shutil
from pathlib import Path
from typing import Optional


class CalibrationService:
    """Adapt calibration backend operations for Qt callbacks.

    The service owns no scientific state. Each method validates backend
    availability and forwards keyword arguments unchanged, keeping widgets
    independent from module import and dependency failures.
    """

    def find_pyfai_calib2(self) -> Optional[str]:
        """Return the path to pyFAI-calib2 if available in the current environment."""

        return shutil.which("pyFAI-calib2")

    def build_pyfai_calib2_command(self, image_path: Optional[str] = None):
        """Build the command used to launch pyFAI-calib2.

        Parameters
        ----------
        image_path:
            Optional 2D image path. If empty, pyFAI-calib2 is launched without
            an input image.
        """

        exe = self.find_pyfai_calib2()

        if exe is None:
            raise FileNotFoundError(
                "Could not find 'pyFAI-calib2' in the current environment.\n"
                "Make sure pyFAI is installed in the same Python environment "
                "used to launch this GUI."
            )

        image_path = (image_path or "").strip()

        if image_path:
            image_path = str(Path(image_path).expanduser())
            args = [image_path]
        else:
            args = []

        return exe, args

    def ensure_backend(self):
        """Import and return the backend module, raising a focused dependency error on failure."""
        if calibration is None:
            raise ImportError("Calibration backend is not available.")

        return calibration

    def compute_xy_files(self, **kwargs):
        """Integrate calibration images into cached azimuthal XY patterns."""
        backend = self.ensure_backend()
        return backend.compute_xy_files(**kwargs)

    def do_peak_fitting(self, **kwargs):
        """Fit the configured calibration peak across azimuthal windows."""
        backend = self.ensure_backend()
        return backend.do_peak_fitting(**kwargs)

    def plot_caked_1d_patterns(self, **kwargs):
        """Plot all one-dimensional patterns produced for configured azimuthal sectors."""
        backend = self.ensure_backend()
        return backend.plot_caked_1D_patterns(**kwargs)

    def plot_detector_and_cake(self, **kwargs):
        """Plot a bare detector image beside its two-dimensional cake."""
        backend = self.ensure_backend()
        return backend.plot_detector_and_cake(**kwargs)

    def plot_property_vs_azimuth(self, **kwargs):
        """Plot one stored fitted calibration property as a function of azimuth."""
        backend = self.ensure_backend()
        return backend.plot_property_vs_azimuth(**kwargs)

    def analyze_cake_azimuthal_distribution(self, **kwargs):
        """Analyze q-band intensity distributions versus calibration-cake azimuth."""
        backend = self.ensure_backend()
        return backend.analyze_cake_azimuthal_distribution(**kwargs)

    def plot_cake_azimuthal_distribution_profiles(self, **kwargs):
        """Plot already-computed calibration-cake azimuthal distribution tables."""
        backend = self.ensure_backend()
        return backend.plot_cake_azimuthal_distribution_profiles(**kwargs)

    def inspect_id09_scan(self, **kwargs):
        """Return motor candidates and image count for an ID09 BLISS scan."""
        from trxrdpy.analysis.ESRF_ID09 import calibration as id09_calibration
        return id09_calibration.inspect_scan(**kwargs)

    def create_id09_dark(self, *, mode="all_frames", delay_ref=None, **kwargs):
        """Create a standard dark from all frames or one selected delay."""
        if mode == "all_frames":
            from trxrdpy.analysis.ESRF_ID09 import calibration as id09_calibration
            return id09_calibration.create_dark_from_scan(**kwargs)
        if mode == "delay":
            from trxrdpy.analysis.ESRF_ID09 import datared
            if delay_ref is None:
                raise ValueError("delay_ref is required for delay mode")
            return datared.create_dark_from_ref_delay(delay_ref=delay_ref, **kwargs)
        raise ValueError("Dark mode must be all_frames or delay")

    def run_id09_motor_scan(self, **kwargs):
        """Integrate and compare an ID09 motor scan against its reference."""
        from trxrdpy.analysis.ESRF_ID09 import calibration as id09_calibration
        return id09_calibration.run_motor_scan(**kwargs)
