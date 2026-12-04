"""ID09 motor-scan calibration from frame-aligned BLISS HDF5 data."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Optional, Sequence

import h5py
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
import numpy as np

from ..common import azimint_utils, general_utils
from ..common.paths import AnalysisPaths
from .azimint import ESRFScanSource, resolve_calibration


def _integral(y: np.ndarray, x: np.ndarray) -> float:
    """Integrate on NumPy versions with either trapezoid API name."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(finite) < 2:
        return float("nan")
    order = np.argsort(x[finite])
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = getattr(np, "trapz")
    return float(trapezoid(y[finite][order], x[finite][order]))


def _source(sample_name, dataset, scan_nb, paths, raw_sample_name=None):
    source = ESRFScanSource(
        sample_name=str(sample_name), dataset=int(dataset), scan_nb=int(scan_nb),
        paths=paths, raw_sample_name=raw_sample_name,
    )
    if not source.raw_h5_path.is_file():
        raise FileNotFoundError(source.raw_h5_path)
    return source


def _scan_group(h5, scan_nb):
    key = f"{int(scan_nb)}.1"
    if key not in h5:
        raise KeyError(f"Scan {key} is missing from {h5.filename}")
    group = h5[key]
    if "measurement/rayonix" not in group:
        raise KeyError(f"Scan {key} has no measurement/rayonix images")
    return group


def _image_count(images) -> int:
    if images.ndim == 2:
        return 1
    if images.ndim == 3:
        return int(images.shape[0])
    raise ValueError(f"measurement/rayonix must be 2D or 3D, got shape {images.shape}")


def inspect_scan(*, sample_name: str, dataset: int, scan_nb: int,
                 paths: AnalysisPaths, raw_sample_name: Optional[str] = None) -> dict:
    """List frame-aligned measured motors and suggest those named in the scan title."""
    source = _source(sample_name, dataset, scan_nb, paths, raw_sample_name)
    with h5py.File(source.raw_h5_path, "r") as h5:
        group = _scan_group(h5, scan_nb)
        images = group["measurement/rayonix"]
        nframes = _image_count(images)
        title = group["title"][()] if "title" in group else b""
        title = title.decode(errors="replace") if isinstance(title, bytes) else str(title)
        candidates = []
        for name, ds in group["measurement"].items():
            if (isinstance(ds, h5py.Dataset) and ds.ndim == 1
                    and ds.shape[0] == nframes and np.issubdtype(ds.dtype, np.number)
                    and name not in {"elapsed_time", "epoch", "srcur", "sbcur"}
                    and not name.startswith(("pd", "rayonix_roi"))):
                candidates.append(name)
        words = title.split()
        suggested = [name for name in candidates if name in words]
        return {"file": str(source.raw_h5_path), "dataset": int(dataset),
                "scan": int(scan_nb), "title": title, "frame_count": nframes,
                "motors": candidates, "suggested_motors": suggested}


def _motor_values(group, motor: str, nframes: int) -> np.ndarray:
    path = f"measurement/{motor}"
    if path not in group:
        raise KeyError(f"Motor {motor!r} is absent from {path}")
    values = np.asarray(group[path], dtype=float)
    if values.ndim != 1 or len(values) != nframes:
        raise ValueError(
            f"{path} has {len(values)} values but measurement/rayonix has {nframes} images; "
            "frame alignment is ambiguous."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path} contains nonfinite motor values")
    return values


def _safe_motor(motor: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", motor):
        raise ValueError("Motor name must contain only letters, digits, and underscores")
    return motor


def _groups(values: np.ndarray, tolerance: float) -> list[list[int]]:
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("motor_tolerance must be finite and nonnegative")
    groups: list[list[int]] = []
    centers: list[float] = []
    for index, value in enumerate(values):
        match = next((i for i, center in enumerate(centers)
                      if abs(value - center) <= tolerance), None)
        if match is None:
            groups.append([index]); centers.append(float(value))
        else:
            groups[match].append(index)
            centers[match] = float(np.mean(values[groups[match]]))
    return groups


def _background_windows(q_range: tuple[float, float], mode: str,
                        custom: Optional[tuple[float, float]]):
    """Use the adjacent or explicit background convention of differential analysis."""
    q0, q1 = map(float, q_range)
    width = q1 - q0
    if mode == "before":
        return [(q0 - width, q0)], 1.0
    if mode == "after":
        return [(q1, q1 + width)], 1.0
    if mode == "avg":
        return [(q0 - width, q0), (q1, q1 + width)], 1.0
    if mode == "custom":
        if custom is None or len(custom) != 2 or not np.isfinite(custom).all():
            raise ValueError("custom background requires a finite two-value q range")
        b0, b1 = map(float, custom)
        if b0 >= b1:
            raise ValueError("background q range must increase")
        if b0 < q1 and b1 > q0:
            raise ValueError("background q range must not overlap the signal range")
        return [(b0, b1)], width / (b1 - b0)
    raise ValueError("background_mode must be before, after, avg, or custom")


def _mean_images(images, indices: Sequence[int]) -> np.ndarray:
    if not indices:
        raise ValueError("No detector frames selected")
    summed = None
    for index in indices:
        frame = np.asarray(images[()] if images.ndim == 2 else images[int(index)],
                           dtype=np.float64)
        if frame.ndim != 2:
            raise ValueError(f"Detector frame {index} is not two dimensional")
        if summed is None:
            summed = np.zeros_like(frame, dtype=np.float64)
        summed += frame
    return summed / len(indices)


def create_dark_from_scan(*, sample_name: str, dataset: int, scan_nb: int,
                          temperature_K: int, paths: AnalysisPaths,
                          raw_sample_name: Optional[str] = None,
                          overwrite: bool = False) -> Path:
    """Average every image in a non-delay ID09 scan into a standard dark image."""
    source = _source(sample_name, dataset, scan_nb, paths, raw_sample_name)
    dark = azimint_utils.DarkDataset(
        sample_name, temperature_K, dark_tag=general_utils.scan_tag(int(scan_nb)),
        paths=paths,
    )
    output = dark.img_path()
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    with h5py.File(source.raw_h5_path, "r") as h5:
        images = _scan_group(h5, scan_nb)["measurement/rayonix"]
        nframes = _image_count(images)
        averaged = _mean_images(images, range(nframes))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, averaged)
    output.with_suffix(".json").write_text(json.dumps({
        "source_file": str(source.raw_h5_path), "dataset": int(dataset),
        "scan": int(scan_nb), "frames": nframes, "selection": "all_frames",
    }, indent=2))
    return output


def _plot_results(output: Path, motor: str, q: np.ndarray, absolute: np.ndarray,
                  differences: np.ndarray, positions: np.ndarray,
                  metrics: list[dict], q_range: tuple[float, float],
                  background_windows: list[tuple[float, float]],
                  reference_image: np.ndarray, reference_intensity: np.ndarray,
                  save_format: str, save_dpi: int, prefix: str = "",
                  include_detector: bool = True, normalize: bool = True,
                  azimuthal_window: tuple[float, float] = (-90.0, 90.0)):
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    paths = []
    unit = "normalized intensity" if normalize else "intensity"
    cmap = colormaps["Blues"]
    lo, hi = float(np.min(positions)), float(np.max(positions))
    color_norm = Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1)
    sector_title = f"azimuth {azimuthal_window[0]:g}° to {azimuthal_window[1]:g}°"

    def canvas(figsize=(8.5, 5.2)):
        fig = Figure(figsize=figsize, facecolor="white", layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e9ef", linewidth=0.8)
        ax.set_axisbelow(True)
        return fig, ax

    for kind, curves, ylabel in (("patterns", absolute, unit.capitalize()),
                                ("differences", differences, f"Difference in {unit}")):
        fig, ax = canvas()
        for position, curve in zip(positions, curves):
            ax.plot(q, curve, lw=1.35,
                    color=cmap(0.35 + 0.55 * color_norm(position)),
                    label=f"{motor} = {position:.4g}")
        if kind == "patterns":
            ax.plot(q, reference_intensity, color="#273043", linestyle="--",
                    lw=1.8, label="Reference")
        else:
            ax.axhline(0, color="#273043", lw=0.9)
        ax.axvspan(*q_range, color="#2563a6", alpha=0.12, label="Signal q range")
        for background_window in background_windows:
            ax.axvspan(*background_window, color="#7b8794", alpha=0.13,
                       label="Background q range" if background_window == background_windows[0] else None)
        ax.set(xlabel="q (Å⁻¹)", ylabel=ylabel,
               title=f"ID09 {motor} scan · {kind.capitalize()}\n{sector_title}")
        if len(positions) <= 12:
            ax.legend(fontsize=8, ncol=2, frameon=False)
        else:
            scalar = fig.colorbar(
                ScalarMappable(norm=color_norm, cmap=cmap),
                ax=ax, pad=0.02,
            )
            scalar.set_label(motor)
            if kind == "patterns":
                ax.legend(handles=[ax.lines[-1]], frameon=False, loc="best")
        path = figures / f"{prefix}{kind}.{save_format}"
        fig.savefig(path, dpi=save_dpi)
        paths.append(path)
    fig, ax = canvas()
    unsigned = [row["absolute_integral"] for row in metrics]
    background = [row["background_absolute_integral"] for row in metrics]
    ax.plot(positions, unsigned, "o-", color="#2563a6", lw=2, markersize=4,
            label="Signal ∫ |ΔI(q)| dq")
    ax.plot(positions, background, "o--", color="#687786", lw=1.6,
            markersize=3.5, label="Background ∫ |ΔI(q)| dq")
    ax.fill_between(positions, 0, background, color="#687786", alpha=0.08)
    ax.set(xlabel=motor, ylabel=f"Integrated absolute difference in {unit}",
           title=f"ID09 calibration response · {motor}\n{sector_title}")
    ax.legend(frameon=False, loc="best")
    path = figures / f"{prefix}response.{save_format}"
    fig.savefig(path, dpi=save_dpi)
    paths.append(path)
    if include_detector:
        fig, ax = canvas((6.4, 5.8))
        finite = reference_image[np.isfinite(reference_image)]
        limits = np.percentile(finite, [1, 99.5]) if finite.size else (0, 1)
        rendered = ax.imshow(reference_image, origin="lower", cmap="cividis",
                             aspect="equal", vmin=limits[0],
                             vmax=limits[1] if limits[1] > limits[0] else limits[0] + 1)
        fig.colorbar(rendered, ax=ax, pad=0.02, label="Detector counts")
        ax.set(xlabel="Detector x (pixel)", ylabel="Detector y (pixel)",
               title="ID09 reference detector image")
        path = figures / f"reference_detector.{save_format}"
        fig.savefig(path, dpi=save_dpi)
        paths.append(path)
    return paths


def run_motor_scan(*, sample_name: str, dataset: int, scan_nb: int,
                   temperature_K: int, paths: AnalysisPaths, motor: str,
                   reference_mode: str, q_range: tuple[float, float],
                   background_mode: str = "after",
                   background_range: Optional[tuple[float, float]] = None,
                   reference_scan: Optional[int] = None,
                   reference_dataset: Optional[int] = None,
                   reference_frame: Optional[int] = None,
                   reference_motor_value: Optional[float] = None,
                   raw_sample_name: Optional[str] = None,
                   poni_path: Optional[str] = None, mask_edf_path: Optional[str] = None,
                   azimuthal_range: tuple[float, float] = (-90.0, 90.0),
                   azimuthal_edges: Optional[Sequence[float]] = None,
                   include_full: bool = True,
                   npt: int = 1000, normalize: bool = True,
                   q_norm_range: tuple[float, float] = (2.65, 2.75),
                   azim_offset_deg: float = -90.0,
                   polarization_factor: Optional[float] = None,
                   motor_tolerance: float = 0.0, overwrite: bool = False,
                   save_format: str = "png", save_dpi: int = 300) -> dict:
    """Integrate a motor scan and save absolute, differential, metric, and plot products."""
    motor = _safe_motor(motor.strip())
    if reference_mode not in {"dark_scan", "frame", "motor_value"}:
        raise ValueError("reference_mode must be dark_scan, frame, or motor_value")
    if not np.isfinite(q_range).all() or q_range[0] >= q_range[1]:
        raise ValueError("q_range must be finite and increasing")
    background_windows, background_scale = _background_windows(
        q_range, background_mode, background_range)
    if npt < 2 or save_dpi < 1 or save_format not in {"png", "pdf", "svg"}:
        raise ValueError("Invalid integration or figure settings")
    source = _source(sample_name, dataset, scan_nb, paths, raw_sample_name)
    if poni_path is None or mask_edf_path is None:
        poni_path, mask_edf_path = resolve_calibration(
            sample_name=sample_name, paths=paths,
            poni_path=poni_path, mask_edf_path=mask_edf_path,
        )
    integrator = azimint_utils.AzimIntegrator(
        poni_path=poni_path, mask_edf_path=mask_edf_path, npt=npt,
        normalize=False, q_norm_range=q_norm_range,
        azim_offset_deg=azim_offset_deg, polarization_factor=polarization_factor,
    )

    def integrate_image(image, window):
        q, intensity = integrator.integrate1d(image, window)
        q = np.asarray(q, dtype=float)
        intensity = np.asarray(intensity, dtype=float)
        factor = 1.0
        if normalize:
            selection = ((q >= q_norm_range[0]) & (q <= q_norm_range[1])
                         & np.isfinite(intensity))
            if np.count_nonzero(selection) < 2:
                raise ValueError(
                    f"q_norm_range needs two finite points in azimuth window {window}"
                )
            factor = float(np.mean(intensity[selection]))
            if not np.isfinite(factor) or factor == 0:
                raise ValueError(
                    f"Cannot normalize the pattern in azimuth window {window}: "
                    "the q-range mean is zero or nonfinite"
                )
            intensity = intensity / factor
        return q, intensity, factor
    windows = ([tuple(map(float, azimuthal_range))] if azimuthal_edges is None else
               azimint_utils.AzimIntegrator.build_windows(
                   np.asarray(azimuthal_edges, dtype=float),
                   include_full=include_full, full_range=azimuthal_range))
    if not windows:
        raise ValueError("Select at least one azimuthal integration window")
    output = (paths.analysis_root / str(sample_name) /
              f"temperature_{int(temperature_K)}K" / "calibration" / motor /
              general_utils.scan_tag(int(scan_nb)))
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"Calibration output exists: {output}. Enable overwrite to replace it.")
    with h5py.File(source.raw_h5_path, "r") as h5:
        group = _scan_group(h5, scan_nb)
        images = group["measurement/rayonix"]
        nframes = _image_count(images)
        if not nframes:
            raise ValueError("The scan has no Rayonix frames")
        values = _motor_values(group, motor, nframes)
        energy = group["measurement"].get("mono1e")
        if energy is not None and energy.ndim == 1 and len(energy) == nframes:
            measured_energy = np.asarray(energy, dtype=float)
            if np.isfinite(measured_energy).all() and np.ptp(measured_energy) > 0.001:
                raise ValueError(
                    "X-ray energy varies across this scan; one fixed-wavelength PONI "
                    "cannot supply a common q grid for this motor analysis."
                )
        grouped = _groups(values, float(motor_tolerance))
        if reference_mode == "frame":
            if reference_frame is None or not 0 <= int(reference_frame) < nframes:
                raise ValueError(f"reference_frame must be 0 through {nframes - 1}")
            indices = [int(reference_frame)]
            reference = _mean_images(images, indices)
            reference_info = {"mode": "frame", "dataset": int(dataset),
                              "scan": int(scan_nb), "frames": indices,
                              "actual_motor_value": float(values[indices[0]])}
        elif reference_mode == "motor_value":
            if reference_motor_value is None or not np.isfinite(reference_motor_value):
                raise ValueError("A finite reference_motor_value is required")
            group_index = int(np.argmin([
                abs(float(np.mean(values[indices])) - float(reference_motor_value))
                for indices in grouped
            ]))
            indices = grouped[group_index]
            reference = _mean_images(images, indices)
            reference_info = {"mode": "motor_value", "dataset": int(dataset),
                              "scan": int(scan_nb), "frames": indices,
                              "requested_motor_value": float(reference_motor_value),
                              "actual_motor_value": float(np.mean(values[indices]))}
        else:
            if reference_scan is None:
                raise ValueError("reference_scan is required for dark_scan mode")
            ref_dataset = int(dataset if reference_dataset is None else reference_dataset)
            ref_source = _source(sample_name, ref_dataset, reference_scan, paths, raw_sample_name)
            with h5py.File(ref_source.raw_h5_path, "r") as ref_h5:
                ref_images = _scan_group(ref_h5, reference_scan)["measurement/rayonix"]
                reference = _mean_images(ref_images, range(_image_count(ref_images)))
            reference_info = {"mode": "dark_scan", "dataset": ref_dataset,
                              "scan": int(reference_scan), "frames": "all",
                              "file": str(ref_source.raw_h5_path)}
        references = []
        for window in windows:
            q_ref, ref_intensity, ref_factor = integrate_image(reference, window)
            step = float(np.median(np.diff(q_ref))) if len(q_ref) > 1 else 0.0
            margin = abs(step) / 2
            regions = [("signal", q_range)] + [
                ("background", bounds) for bounds in background_windows
            ]
            for label, bounds in regions:
                if bounds[0] < np.min(q_ref) - margin or bounds[1] > np.max(q_ref) + margin:
                    raise ValueError(
                        f"{label} q range {bounds} lies outside the detector q coverage "
                        f"for azimuth window {window}"
                    )
            selected = (q_ref >= q_range[0]) & (q_ref <= q_range[1])
            if np.count_nonzero(selected) < 2:
                raise ValueError(f"q_range needs two q points in azimuth window {window}")
            for b0, b1 in background_windows:
                if np.count_nonzero((q_ref >= b0) & (q_ref <= b1)) < 2:
                    raise ValueError(
                        f"Background q range {(b0, b1)} needs two q points "
                        f"in azimuth window {window}"
                    )
            references.append((q_ref, ref_intensity, ref_factor))
        xy_records = []
        metrics = []
        positions = []
        per_window = [dict(absolute=[], differences=[], metrics=[]) for _ in windows]
        output.mkdir(parents=True, exist_ok=True)
        image_dir = output / "2D_images"; image_dir.mkdir(exist_ok=True)
        xy_dir = output / "xy_files"; xy_dir.mkdir(exist_ok=True)
        for point, indices in enumerate(grouped):
            position = float(np.mean(values[indices]))
            image = _mean_images(images, indices)
            if image.shape != reference.shape:
                raise ValueError("Reference and scan detector image shapes differ")
            stem = f"point_{point:04d}"
            image_path = image_dir / f"{stem}.npy"
            np.save(image_path, image.astype(np.float32))
            positions.append(position)
            for window_index, window in enumerate(windows):
                q_ref, ref_intensity, _ref_factor = references[window_index]
                q, intensity, normalization_factor = integrate_image(image, window)
                if q.shape != q_ref.shape or not np.allclose(q, q_ref, rtol=1e-8, atol=1e-10):
                    raise ValueError("Reference and scan q grids differ")
                difference = intensity - ref_intensity
                selected = (q >= q_range[0]) & (q <= q_range[1])
                background_integrals = [
                    _integral(np.abs(difference[(q >= b0) & (q <= b1)]),
                              q[(q >= b0) & (q <= b1)])
                    for b0, b1 in background_windows
                ]
                signal_integral = _integral(np.abs(difference[selected]), q[selected])
                background_integral = float(np.mean(background_integrals)) * background_scale
                if not np.isfinite(signal_integral) or not np.isfinite(background_integral):
                    raise ValueError(
                        f"Too few finite differential points for {motor}={position:g}, "
                        f"azimuth window {window}"
                    )
                sector = f"sector_{window_index:02d}"
                theta = general_utils.q_to_two_theta(q, integrator._ai.wavelength)
                abs_path = xy_dir / f"{stem}_{sector}_absolute.xy"
                diff_path = xy_dir / f"{stem}_{sector}_difference.xy"
                general_utils.save_xy(abs_path, theta, intensity)
                general_utils.save_xy(diff_path, theta, difference)
                row = {"dataset": int(dataset), "scan": int(scan_nb),
                       "point": point, "motor_value": position,
                       "azimuthal_window": str(tuple(window)),
                       "frame_indices": ";".join(map(str, indices)),
                       "absolute_integral": signal_integral,
                       "background_absolute_integral": background_integral}
                metrics.append(row)
                xy_records.append({"point": point, "motor_value": position,
                                   "azimuthal_window": list(window),
                                   "frames": indices, "image": str(image_path),
                                   "normalization_factor": normalization_factor,
                                   "absolute_xy": str(abs_path), "difference_xy": str(diff_path)})
                per_window[window_index]["absolute"].append(intensity)
                per_window[window_index]["differences"].append(difference)
                per_window[window_index]["metrics"].append(row)
    ref_image_path = output / "2D_images" / "reference.npy"
    np.save(ref_image_path, reference.astype(np.float32))
    reference_xy_paths = []
    for window_index, (q_ref, ref_intensity, _ref_factor) in enumerate(references):
        reference_xy_path = output / "xy_files" / f"reference_sector_{window_index:02d}.xy"
        general_utils.save_xy(reference_xy_path,
                              general_utils.q_to_two_theta(q_ref, integrator._ai.wavelength),
                              ref_intensity)
        reference_xy_paths.append(reference_xy_path)
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader(); writer.writerows(metrics)
    figure_paths = []
    interactive_paths = []
    for window_index, (q_ref, ref_intensity, _ref_factor) in enumerate(references):
        series = per_window[window_index]
        interactive_path = output / f"sector_{window_index:02d}_data.npz"
        np.savez_compressed(
            interactive_path, q=q_ref, positions=np.asarray(positions),
            absolute=np.asarray(series["absolute"]),
            differences=np.asarray(series["differences"]),
            reference=ref_intensity,
            signal_integral=np.asarray([row["absolute_integral"] for row in series["metrics"]]),
            background_integral=np.asarray([
                row["background_absolute_integral"] for row in series["metrics"]]),
            azimuthal_window=np.asarray(windows[window_index]),
            q_range=np.asarray(q_range),
            background_windows=np.asarray(background_windows),
        )
        interactive_paths.append(interactive_path)
        figure_paths.extend(_plot_results(
            output, motor, q_ref, np.asarray(series["absolute"]),
            np.asarray(series["differences"]), np.asarray(positions),
            series["metrics"], q_range, background_windows, reference, ref_intensity,
            save_format, save_dpi, prefix=f"sector_{window_index:02d}_",
            include_detector=window_index == 0, normalize=normalize,
            azimuthal_window=windows[window_index],
        ))
    metadata = {"source_file": str(source.raw_h5_path), "sample_name": sample_name,
                "dataset": int(dataset), "scan": int(scan_nb),
                "temperature_K": int(temperature_K), "motor": motor,
                "motor_tolerance": float(motor_tolerance), "reference": reference_info,
                "poni_path": str(poni_path), "mask_edf_path": str(mask_edf_path),
                "azimuthal_windows": [list(window) for window in windows],
                "azim_offset_deg": azim_offset_deg,
                "polarization_factor": polarization_factor, "npt": npt,
                "normalize": normalize, "q_norm_range": list(q_norm_range),
                "normalization_method": "per-pattern finite mean in q_norm_range" if normalize else "none",
                "reference_normalization_factors": [item[2] for item in references],
                "q_range": list(q_range), "background_mode": background_mode,
                "background_windows": [list(bounds) for bounds in background_windows],
                "background_scale": background_scale,
                "reference_image": str(ref_image_path),
                "reference_xy": [str(path) for path in reference_xy_paths],
                "points": xy_records,
                "interactive_data": [str(path) for path in interactive_paths],
                "figures": [str(path) for path in figure_paths]}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    if overwrite:
        kept_images = {str(ref_image_path), *(item["image"] for item in xy_records)}
        kept_xy = {*(item["absolute_xy"] for item in xy_records),
                   *(item["difference_xy"] for item in xy_records),
                   *(str(path) for path in reference_xy_paths)}
        kept_figures = {str(path) for path in figure_paths}
        for folder, pattern, kept in (
            (image_dir, "*.npy", kept_images),
            (xy_dir, "*.xy", kept_xy),
            (output / "figures", "*.*", kept_figures),
        ):
            for old_path in folder.glob(pattern):
                if str(old_path) not in kept:
                    old_path.unlink()
        for old_path in output.glob("sector_*_data.npz"):
            if old_path not in interactive_paths:
                old_path.unlink()
    return {"output_dir": output, "metrics_path": output / "metrics.csv",
            "figures": figure_paths, "interactive_data": interactive_paths,
            "points": len(grouped), "reference": reference_info}
