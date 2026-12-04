#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import json

from pathlib import Path
from typing import List, Optional, Union

from tqdm.auto import tqdm

import txs

try:
    from ..common.paths import AnalysisPaths
    from ..common import general_utils
    from ..common import azimint_utils as common_azimint_utils
    from .azimint import delay_token_to_fs
except Exception:
    from trxrdpy.analysis.common.paths import AnalysisPaths
    from trxrdpy.analysis.common import general_utils
    from trxrdpy.analysis.common import azimint_utils as common_azimint_utils
    from trxrdpy.analysis.ESRF_ID09.azimint import delay_token_to_fs


DarkDataset = common_azimint_utils.DarkDataset
DelayDataset = common_azimint_utils.DelayDataset


def _resolve_paths(
    *,
    paths: Optional[AnalysisPaths] = None,
    path_root: Optional[Union[str, Path]] = None,
    raw_subdir: Union[str, Path] = "RAW_DATA",
    analysis_subdir: Union[str, Path] = "analysis",
) -> AnalysisPaths:
    """Resolve ID09 raw and analysis roots from modern or legacy arguments."""
    if paths is not None:
        return paths

    if path_root is None:
        raise ValueError(
            "Provide either paths=AnalysisPaths(...), or path_root=... "
            "(optionally with raw_subdir=... and analysis_subdir=...)."
        )

    return AnalysisPaths(
        path_root=Path(path_root),
        raw_subdir=str(raw_subdir),
        analysis_subdir=str(analysis_subdir),
    )


def _effective_raw_sample_name(
    sample_name: str,
    raw_sample_name: Optional[str] = None,
) -> str:
    """Select and validate the sample name used in the ID09 raw-data tree."""
    raw_name = sample_name if raw_sample_name is None else raw_sample_name
    raw_name = str(raw_name)

    if len(raw_name.strip()) == 0:
        raise ValueError("raw_sample_name must not be empty.")

    return raw_name


def _open_id09_scan(
    *,
    sample_name: str,
    dataset: int,
    scan_nb: int,
    raw_sample_name: Optional[str] = None,
    paths: Optional[AnalysisPaths] = None,
    path_root: Optional[Union[str, Path]] = None,
    raw_subdir: Union[str, Path] = "RAW_DATA",
    analysis_subdir: Union[str, Path] = "analysis",
):
    """Open a BLISS scan and return its dataset with delay metadata."""
    pths = _resolve_paths(
        paths=paths,
        path_root=path_root,
        raw_subdir=raw_subdir,
        analysis_subdir=analysis_subdir,
    )

    raw_name = _effective_raw_sample_name(
        sample_name=sample_name,
        raw_sample_name=raw_sample_name,
    )

    dataset_dir = (
        Path(pths.raw_root)
        / raw_name
        / f"{raw_name}_{int(dataset):04d}"
    )
    raw_h5_path = dataset_dir / f"{raw_name}_{int(dataset):04d}.h5"

    if not raw_h5_path.exists():
        raise FileNotFoundError(str(raw_h5_path))

    dset = txs.BlissDataset(str(raw_h5_path))
    scan_key = f"{int(scan_nb)}.1"

    try:
        scan = dset[scan_key]
    except Exception as exc:
        raise KeyError(
            f"Could not open scan '{scan_key}' in file: {raw_h5_path}"
        ) from exc

    return pths, raw_h5_path, scan


def _delay_tokens_str(scan, *, digits: int = 1) -> np.ndarray:
    """Format BLISS delay metadata as canonical ID09 delay-token strings."""
    delays = scan.metadata["delay"]
    return np.asarray(txs.utils.t2str(delays, digits=digits), dtype=str)


def _normalize_delay_token(delay) -> str:
    """Convert bytes, strings, or numeric delays to one comparable token."""
    if isinstance(delay, bytes):
        return delay.decode("utf-8")
    if isinstance(delay, str):
        return delay

    try:
        return str(txs.utils.t2str(np.asarray([delay]), digits=1)[0])
    except Exception:
        return str(delay)


def _unique_delay_tokens(scan) -> List[str]:
    """Return delay tokens in first-occurrence order without duplicates."""
    tokens = _delay_tokens_str(scan)
    out = []
    seen = set()

    for tok in tokens:
        tok = str(tok)
        if tok not in seen:
            out.append(tok)
            seen.add(tok)

    return out


def _normalize_delay_selection(scan, delays="all") -> List[str]:
    """Resolve ``"all"`` or explicit delay inputs to canonical token strings."""
    if isinstance(delays, str):
        if delays.lower() == "all":
            return _unique_delay_tokens(scan)
        return [str(delays)]

    if isinstance(delays, (list, tuple, np.ndarray)):
        return [_normalize_delay_token(d) for d in list(delays)]

    return [_normalize_delay_token(delays)]


def _mean_selected_frames(
    scan,
    mask: np.ndarray,
    *,
    show_progress: bool = False,
    progress_desc: Optional[str] = None,
) -> np.ndarray:
    """Average frames matching selected delay tokens, rejecting empty selections."""
    indices = np.flatnonzero(mask)

    if indices.size == 0:
        raise ValueError("No frames selected for averaging.")

    if not show_progress:
        imgs = np.asarray(scan[indices])
        if imgs.size == 0:
            raise ValueError("Selected frame stack is empty.")
        if imgs.ndim == 2:
            return np.asarray(imgs, dtype=np.float64)
        if imgs.ndim != 3:
            raise ValueError(
                "Selected detector frames must form a 3D stack; "
                f"got shape {imgs.shape}."
            )
        return np.mean(imgs, axis=0)

    sum_img = None
    n_used = 0
    batch_size = 32

    progress = tqdm(
        total=int(indices.size),
        desc=progress_desc or "Averaging frames",
        leave=False,
        unit="frame",
    )

    try:
        for start in range(0, int(indices.size), batch_size):
            batch_indices = indices[start : start + batch_size]
            imgs = np.asarray(scan[batch_indices], dtype=np.float64)
            if imgs.ndim == 2:
                imgs = imgs[np.newaxis, :, :]
            if imgs.ndim != 3:
                raise ValueError(
                    "Selected detector frames must form a 3D stack; "
                    f"got shape {imgs.shape}."
                )

            batch_sum = np.sum(imgs, axis=0, dtype=np.float64)
            if sum_img is None:
                sum_img = np.zeros_like(batch_sum, dtype=np.float64)

            sum_img += batch_sum
            n_used += int(imgs.shape[0])
            progress.update(int(imgs.shape[0]))
    finally:
        progress.close()

    if sum_img is None or n_used == 0:
        raise ValueError("No valid frames were accumulated.")

    return sum_img / float(n_used)


def get_2D_img(
    sample_name,
    dataset,
    scan_nb,
    delay,
    *,
    raw_sample_name: Optional[str] = None,
    paths: Optional[AnalysisPaths] = None,
    path_root: Optional[Union[str, Path]] = None,
    raw_subdir: Union[str, Path] = "RAW_DATA",
    analysis_subdir: Union[str, Path] = "analysis",
    show_progress: bool = False,
):
    """Average detector frames selected from an ID09 BLISS scan.

    Frames are selected by delay token when provided and returned as one 2D
    floating-point image. This function does not write the result to disk.

    Parameters
    ----------
    sample_name : str
        Analysis-facing sample identifier.
    dataset : int
        ID09 dataset number used in the BLISS dataset folder and filename.
    scan_nb : int
        BLISS scan number within the dataset.
    delay : str or number
        Delay token or value matched against formatted BLISS delay metadata.
    raw_sample_name : str or None
        Optional raw-data sample name when it differs from ``sample_name``.
    paths : AnalysisPaths or None
        Preferred raw and analysis path configuration.
    path_root, raw_subdir, analysis_subdir : path-like
        Legacy path arguments used only when ``paths`` is omitted.
    show_progress : bool
        Show batched selected-frame averaging progress.

    Returns
    -------
    numpy.ndarray
        Mean two-dimensional detector image for the selected delay.

    Raises
    ------
    FileNotFoundError
        If the BLISS dataset file cannot be located.
    ValueError
        If no detector frames match the requested delay.
    """
    _, _, scan = _open_id09_scan(
        sample_name=sample_name,
        raw_sample_name=raw_sample_name,
        dataset=dataset,
        scan_nb=scan_nb,
        paths=paths,
        path_root=path_root,
        raw_subdir=raw_subdir,
        analysis_subdir=analysis_subdir,
    )

    delay_token = _normalize_delay_token(delay)
    delays_str = _delay_tokens_str(scan)
    mask = delays_str == delay_token
    return np.asarray(
        _mean_selected_frames(
            scan,
            mask,
            show_progress=bool(show_progress),
            progress_desc=f"Averaging delay {delay_token}",
        )
    )


def create_dark_from_ref_delay(
    sample_name,
    dataset,
    scan_nb,
    delay_ref,
    temperature_K,
    *,
    raw_sample_name: Optional[str] = None,
    overwrite: bool = True,
    paths: Optional[AnalysisPaths] = None,
    path_root: Optional[Union[str, Path]] = None,
    raw_subdir: Union[str, Path] = "RAW_DATA",
    analysis_subdir: Union[str, Path] = "analysis",
    show_progress: bool = True,
):
    """Create a standardized ID09 dark image from a reference-delay selection.

    The averaged image is written to the shared dark-scan directory structure
    so downstream integration can treat it like other facility dark datasets.

    Parameters
    ----------
    sample_name : str
        Analysis-facing sample identifier.
    dataset, scan_nb : int
        ID09 dataset and BLISS scan numbers.
    delay_ref : str or number
        Reference-delay token whose frames are averaged as the dark image.
    temperature_K : int
        Sample temperature in kelvin used in the standardized output path.
    raw_sample_name : str or None
        Optional raw-data sample name override.
    overwrite : bool
        Replace an existing standardized dark image when true.
    paths : AnalysisPaths or None
        Preferred raw and analysis path configuration.
    path_root, raw_subdir, analysis_subdir : path-like
        Legacy path arguments used only when ``paths`` is omitted.
    show_progress : bool
        Show batched selected-frame averaging progress.

    Returns
    -------
    str
        Filesystem path of the written ``.npy`` dark image.
    """
    pths = _resolve_paths(
        paths=paths,
        path_root=path_root,
        raw_subdir=raw_subdir,
        analysis_subdir=analysis_subdir,
    )

    final_img = get_2D_img(
        sample_name=sample_name,
        raw_sample_name=raw_sample_name,
        dataset=dataset,
        scan_nb=scan_nb,
        delay=delay_ref,
        paths=pths,
        show_progress=show_progress,
    )

    dark_ds = DarkDataset(
        sample_name=sample_name,
        temperature_K=temperature_K,
        dark_tag=general_utils.scan_tag(int(scan_nb)),
        paths=pths,
    )

    file_path = dark_ds.img_path()
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if file_path.exists() and (not bool(overwrite)):
        raise FileExistsError(f"File exists: {file_path}")

    np.save(str(file_path), final_img)
    raw_name = _effective_raw_sample_name(sample_name, raw_sample_name)
    raw_file = (
        Path(pths.raw_root) / raw_name / f"{raw_name}_{int(dataset):04d}"
        / f"{raw_name}_{int(dataset):04d}.h5"
    )
    file_path.with_suffix(".json").write_text(json.dumps({
        "source_file": str(raw_file), "dataset": int(dataset),
        "scan": int(scan_nb), "selection": "reference_delay",
        "delay_ref": str(delay_ref),
    }, indent=2))
    return str(file_path)


def create_final_2D_images(
    sample_name,
    dataset,
    scan_nb,
    temperature_K,
    excitation_wl_nm,
    fluence_mJ_cm2,
    time_window_fs,
    delays="all",
    *,
    raw_sample_name: Optional[str] = None,
    overwrite: bool = True,
    paths: Optional[AnalysisPaths] = None,
    path_root: Optional[Union[str, Path]] = None,
    raw_subdir: Union[str, Path] = "RAW_DATA",
    analysis_subdir: Union[str, Path] = "analysis",
    show_progress: bool = True,
    show_frame_progress: bool = False,
):
    """Export averaged ID09 detector images for the requested delay points.

    BLISS delay tokens are mapped to femtoseconds and each average is saved
    using the cross-facility delay-series filename convention.

    Parameters
    ----------
    sample_name : str
        Analysis-facing sample identifier.
    dataset, scan_nb : int
        ID09 dataset and BLISS scan numbers.
    temperature_K : int
        Sample temperature in kelvin.
    excitation_wl_nm : int or float
        Pump-laser wavelength in nanometres.
    fluence_mJ_cm2 : int or float
        Pump fluence in mJ cm⁻².
    time_window_fs : int
        Temporal averaging-window width in femtoseconds.
    delays : "all", scalar, or sequence
        Delay tokens to export; ``"all"`` preserves first-occurrence order.
    raw_sample_name : str or None
        Optional raw-data sample name override.
    overwrite : bool
        Replace existing standardized images when true.
    paths : AnalysisPaths or None
        Preferred raw and analysis path configuration.
    path_root, raw_subdir, analysis_subdir : path-like
        Legacy path arguments used only when ``paths`` is omitted.
    show_progress : bool
        Show progress over selected delay points.
    show_frame_progress : bool
        Show batched frame progress while averaging each delay.

    Returns
    -------
    list of str
        Paths of all written delay-resolved ``.npy`` images.
    """
    pths, _, scan = _open_id09_scan(
        sample_name=sample_name,
        raw_sample_name=raw_sample_name,
        dataset=dataset,
        scan_nb=scan_nb,
        paths=paths,
        path_root=path_root,
        raw_subdir=raw_subdir,
        analysis_subdir=analysis_subdir,
    )

    selected_delays = _normalize_delay_selection(scan, delays=delays)
    delay_tokens = _delay_tokens_str(scan)
    saved_paths = []

    delay_iterator = selected_delays
    if show_progress:
        delay_iterator = tqdm(
            selected_delays,
            desc=f"Creating delay images ({sample_name}, scan {scan_nb})",
            unit="delay",
        )

    for delay in delay_iterator:
        delay_fs = int(delay_token_to_fs(delay))

        delay_ds = DelayDataset(
            sample_name=sample_name,
            temperature_K=temperature_K,
            excitation_wl_nm=excitation_wl_nm,
            fluence_mJ_cm2=fluence_mJ_cm2,
            time_window_fs=int(time_window_fs),
            delay_fs=delay_fs,
            paths=pths,
        )

        file_path = delay_ds.img_path()
        file_path.parent.mkdir(parents=True, exist_ok=True)

        if file_path.exists() and (not bool(overwrite)):
            raise FileExistsError(f"File exists: {file_path}")

        final_img = _mean_selected_frames(
            scan,
            delay_tokens == str(delay),
            show_progress=bool(show_frame_progress),
            progress_desc=f"Averaging delay {delay}",
        )

        np.save(str(file_path), final_img)
        saved_paths.append(str(file_path))

    return saved_paths
