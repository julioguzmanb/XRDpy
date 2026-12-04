from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import h5py
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from trxrdpy.analysis.ESRF_ID09 import calibration
from trxrdpy.analysis.common.paths import AnalysisPaths


def _fixture(tmp_path, *, short_motor=False):
    paths = AnalysisPaths(path_root=tmp_path, raw_subdir="RAW_DATA")
    raw = paths.raw_root / "sample" / "sample_0004"
    raw.mkdir(parents=True)
    file = raw / "sample_0004.h5"
    with h5py.File(file, "w") as h5:
        dark = h5.create_group("2.1")
        dark.create_dataset("measurement/rayonix", data=np.stack([
            np.ones((3, 3)), np.ones((3, 3)) * 3,
        ]))
        scan = h5.create_group("7.1")
        scan.create_dataset("title", data=b"ascan gony 0 1 2 1")
        scan.create_dataset("measurement/rayonix", data=np.stack([
            np.ones((3, 3)) * 2,
            np.ones((3, 3)) * 4,
            np.ones((3, 3)) * 6,
        ]))
        scan.create_dataset("measurement/gony", data=[0., 0., 1.][:2] if short_motor else [0., 0., 1.])
    return paths


class _Integrator:
    def __init__(self, **kwargs):
        self._ai = type("AI", (), {"wavelength": 1e-10})()

    def integrate1d(self, image, azimuthal_range):
        q = np.array([1., 2., 3., 4., 5., 6.])
        return q, q * float(np.mean(image))


def test_inspect_dark_and_motor_scan_outputs(tmp_path, monkeypatch):
    paths = _fixture(tmp_path)
    common = dict(sample_name="sample", dataset=4, scan_nb=7, paths=paths)
    info = calibration.inspect_scan(**common)
    assert info["motors"] == ["gony"]
    assert info["suggested_motors"] == ["gony"]
    dark_path = calibration.create_dark_from_scan(
        sample_name="sample", dataset=4, scan_nb=2, temperature_K=300, paths=paths)
    np.testing.assert_allclose(np.load(dark_path), 2)
    assert json.loads(dark_path.with_suffix(".json").read_text())["dataset"] == 4
    monkeypatch.setattr(calibration.azimint_utils, "AzimIntegrator", _Integrator)
    result = calibration.run_motor_scan(
        **common, temperature_K=300, motor="gony", reference_mode="dark_scan",
        reference_scan=2, q_range=(1, 3), poni_path="dummy.poni",
        mask_edf_path="dummy.edf", motor_tolerance=0, normalize=False,
    )
    assert result["points"] == 2
    output = result["output_dir"]
    assert output == paths.analysis_root / "sample/temperature_300K/calibration/gony/scan_7"
    with (output / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[0]["motor_value"]) == 0
    assert rows[0]["frame_indices"] == "0;1"
    assert float(rows[0]["absolute_integral"]) == pytest.approx(4)
    assert float(rows[0]["background_absolute_integral"]) == pytest.approx(8)
    assert float(rows[1]["absolute_integral"]) == pytest.approx(16)
    assert "signed_integral" not in rows[0]
    assert (output / "2D_images/reference.npy").is_file()
    assert (output / "xy_files/reference_sector_00.xy").is_file()
    assert len(result["figures"]) == 4
    assert all(path.is_file() for path in result["figures"])
    assert result["interactive_data"][0].is_file()
    custom = calibration.run_motor_scan(
        **common, temperature_K=300, motor="gony", reference_mode="dark_scan",
        reference_scan=2, q_range=(1, 3), background_mode="custom",
        background_range=(4, 5), poni_path="dummy.poni",
        mask_edf_path="dummy.edf", normalize=False, overwrite=True,
    )
    with custom["metrics_path"].open() as handle:
        custom_rows = list(csv.DictReader(handle))
    assert float(custom_rows[0]["background_absolute_integral"]) == pytest.approx(9)
    from PyQt5.QtWidgets import QApplication
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    from trxrdpy.analysis.gui.widgets.id09_calibration_results import (
        ID09CalibrationResultsDialog,
    )
    app = QApplication.instance() or QApplication([])
    dialog = ID09CalibrationResultsDialog(output)
    try:
        assert dialog.tabs.count() == 3
        canvas = dialog.tabs.widget(2).findChild(FigureCanvasQTAgg)
        assert canvas is not None
        legend = canvas.figure.axes[0].get_legend()
        assert all(text.get_picker() for text in legend.get_texts())
        signal_line = canvas.figure.axes[0].lines[0]
        canvas.callbacks.process(
            "pick_event", SimpleNamespace(artist=legend.get_texts()[0]))
        assert not signal_line.get_visible()
    finally:
        dialog.close()
        app.processEvents()


def test_motor_reference_and_mismatched_frames(tmp_path, monkeypatch):
    paths = _fixture(tmp_path)
    monkeypatch.setattr(calibration.azimint_utils, "AzimIntegrator", _Integrator)
    base = dict(sample_name="sample", dataset=4, scan_nb=7, temperature_K=300,
                paths=paths, motor="gony", q_range=(1, 3),
                poni_path="dummy.poni", mask_edf_path="dummy.edf", normalize=False)
    result = calibration.run_motor_scan(
        **base, reference_mode="motor_value", reference_motor_value=0.8)
    assert result["reference"]["frames"] == [2]
    assert result["reference"]["actual_motor_value"] == 1
    with pytest.raises(FileExistsError):
        calibration.run_motor_scan(**base, reference_mode="frame", reference_frame=0)
    short_paths = _fixture(tmp_path / "short", short_motor=True)
    with pytest.raises(ValueError, match="frame alignment"):
        calibration.run_motor_scan(
            **{**base, "paths": short_paths}, reference_mode="frame",
            reference_frame=0)


def test_integral_compatibility(monkeypatch):
    assert calibration._integral(np.array([1., 2.]), np.array([0., 1.])) == 1.5


def test_varying_energy_requires_energy_aware_integration(tmp_path, monkeypatch):
    paths = _fixture(tmp_path)
    source = paths.raw_root / "sample/sample_0004/sample_0004.h5"
    with h5py.File(source, "a") as h5:
        h5["7.1"].create_dataset("measurement/mono1e", data=[15., 16., 17.])
    monkeypatch.setattr(calibration.azimint_utils, "AzimIntegrator", _Integrator)
    with pytest.raises(ValueError, match="energy varies"):
        calibration.run_motor_scan(
            sample_name="sample", dataset=4, scan_nb=7, temperature_K=300,
            paths=paths, motor="gony", reference_mode="frame", reference_frame=0,
            q_range=(1, 3), poni_path="dummy.poni", mask_edf_path="dummy.edf",
            normalize=False,
        )


def test_single_image_dark_scan(tmp_path):
    paths = _fixture(tmp_path)
    raw = paths.raw_root / "sample/sample_0004/sample_0004.h5"
    with h5py.File(raw, "a") as h5:
        h5.create_dataset("9.1/measurement/rayonix", data=np.full((3, 3), 7.0))
    path = calibration.create_dark_from_scan(
        sample_name="sample", dataset=4, scan_nb=9, temperature_K=300,
        paths=paths,
    )
    np.testing.assert_array_equal(np.load(path), np.full((3, 3), 7.0))
    assert json.loads(path.with_suffix(".json").read_text())["frames"] == 1


def test_multiple_azimuth_windows_and_grouped_reference(tmp_path, monkeypatch):
    paths = _fixture(tmp_path)
    monkeypatch.setattr(calibration.azimint_utils, "AzimIntegrator", _Integrator)
    monkeypatch.setattr(
        calibration.azimint_utils.AzimIntegrator, "build_windows",
        staticmethod(lambda edges, include_full, full_range: [(-90., 0.), (0., 90.)]),
        raising=False,
    )
    result = calibration.run_motor_scan(
        sample_name="sample", dataset=4, scan_nb=7, temperature_K=300,
        paths=paths, motor="gony", reference_mode="motor_value",
        reference_motor_value=0.1, q_range=(1, 3),
        azimuthal_edges=(-90, 0, 90), include_full=False,
        poni_path="dummy.poni", mask_edf_path="dummy.edf", save_dpi=40,
        normalize=False,
    )
    assert result["reference"]["frames"] == [0, 1]
    with result["metrics_path"].open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert {row["azimuthal_window"] for row in rows} == {"(-90.0, 0.0)", "(0.0, 90.0)"}
    assert len(result["figures"]) == 7


def test_calibration_gui_exposes_id09_and_saves_controls(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QApplication
    from trxrdpy.analysis.gui.main_window import AnalysisMainWindow

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(AnalysisMainWindow, "_maybe_prompt_restore_autosave", lambda self: None)
    monkeypatch.setattr(AnalysisMainWindow, "_autosave_gui_state", lambda self: None)
    window = AnalysisMainWindow(launch_directory=tmp_path)
    try:
        window.state.path_root = tmp_path
        window.state.facility = "ID09"
        window._on_facility_changed("ID09")
        tab = window.calibration_tab
        assert tab.calib_id09_group.isVisibleTo(tab)
        assert not window.preparation_tab.datared_create_delay_btn.text().startswith("Create ID09 Dark")
        tab.calibration_context.set_values(
            {"sample_name": "sample", "temperature_K": "300", "scan_spec": "[7]"})
        tab.calib_id09_dataset.setText("4")
        tab.calib_id09_reference_mode.setCurrentText("motor_value")
        tab.calib_id09_reference_value.setText("0.15")
        tab.calib_id09_background_mode.setCurrentText("custom")
        tab.calib_id09_background_range.setText("(3.0, 3.2)")
        kwargs = tab._id09_source_kwargs()
        assert kwargs["scan_nb"] == 7 and kwargs["dataset"] == 4
        state = window._collect_gui_state()
        saved = state["tabs"]["calibration"]
        assert saved["calib_id09_dataset"]["value"] == "4"
        assert saved["calib_id09_reference_mode"]["value"] == "motor_value"
        assert saved["calib_id09_reference_value"]["value"] == "0.15"
        assert saved["calib_id09_background_mode"]["value"] == "custom"
        tab.calib_id09_dataset.setText("9")
        tab.calib_id09_reference_mode.setCurrentText("frame")
        tab.calib_id09_background_mode.setCurrentText("before")
        window._apply_gui_state(state)
        assert tab.calib_id09_dataset.text() == "4"
        assert tab.calib_id09_reference_mode.currentText() == "motor_value"
        assert tab.calib_id09_background_mode.currentText() == "custom"
        assert tab.calib_id09_background_range.text() == "(3.0, 3.2)"
    finally:
        window.close()
        app.processEvents()
    monkeypatch.delattr(calibration.np, "trapezoid", raising=False)
    assert calibration._integral(np.array([1., 2.]), np.array([0., 1.])) == 1.5
