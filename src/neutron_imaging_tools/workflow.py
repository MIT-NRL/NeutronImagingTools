"""Versioned workflow recipes and atomic, lossless Zarr v3 checkpoints.

Published stages contain a completion record and may be directories or archives.
Array payloads use lossless compression and a checksum codec where available.
"""

from __future__ import annotations

import copy
import hashlib
import json
from math import prod
import os
from pathlib import Path
import shutil
import sys
import time
from types import MappingProxyType
import uuid
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

from .tiff_fields import is_selector

SCHEMA = "neutron-imaging-tools/workflow-v1"
STAGE_SCHEMA = "neutron-imaging-tools/stage-v1"
RAW_FILTER_SCOPE = "projections_white_dark_after_merge"
TIFF_READER = "nit_tiff_fast_v1"
ANGLE_FIELDS = (
    "SampleTheta1_VAL",
    "SampleTheta1_RVAL",
    "SampleTheta2_VAL",
    "SampleTheta2_RVAL",
    "SampleTheta3_VAL",
    "SampleTheta3_RVAL",
    "SampleTheta_VAL",
    "SampleTheta_RVAL",
    "RotationAngle",
)


def preparation_settings(recipe):
    """Return input, loading and numerical preparation settings for cache comparisons."""
    preparation = copy.deepcopy(recipe["preparation"])
    for key in ("outliers", "normalized_outliers"):
        options = preparation.get(key, {})
        if options.get("enabled"):
            # Older active filters omitted the shared calibration default.
            options.setdefault("threshold_mode", "shared")
    if preparation.get("outliers", {}).get("enabled"):
        preparation.setdefault("raw_filter_scope", RAW_FILTER_SCOPE)
    return {"input": recipe["input"], "loading": recipe["loading"], "preparation": preparation}


def default_recipe():
    """Return a fresh recipe; file order is acquisition order."""
    return {
        "schema": SCHEMA,
        "input": {"projection_files": [], "white_files": [], "dark_files": []},
        "loading": {
            "reader": TIFF_READER,
            "crop": None,
            "binning": [1, 1],
            "stride": 1,
            "max_projections": None,
        },
        "preparation": {
            "reference_method": "mad_adaptive",
            "reference_params": {},
            "white_alignment": None,
            "outliers": {
                "enabled": False,
                "method": "median",
                "threshold": 8.0,
                "size": 5,
            },
            "normalized_outliers": {
                "enabled": False,
                "backend": "auto",
                "dif": "auto",
                "threshold": 5.0,
                "size": 3,
                "symmetric": True,
                "threshold_mode": "shared",
            },
            "dose_roi": None,
            "ring_method": "none",
            "ring": {},
            "denoise": "none",
            "denoise_params": {},
        },
        "geometry": {
            "center": None,
            "roll_deg": 0.0,
            "pixel_size_mm": 0.05,
            "correction": "model",
            "estimator": "consensus",
        },
        "reconstruction": {
            "backend": "leap",
            "method": "FBP",
            "num_iter": 20,
            "chunk_size": 16,
            "pad_each": 4,
            "z_range": None,
            "preconditioner": "SQS",
            "regularization": {},
        },
        "execution": {
            "cpus": 10,
            "gpus": 1,
            "memory_gb": 20,
            "walltime": "05:00:00",
            "partition": "mit_normal_gpu",
            "account": None,
            "python": sys.executable,
        },
        "output": {"directory": ""},
    }


def _jsonable(value):
    if isinstance(value, dict) or isinstance(value, MappingProxyType):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def canonical_json(value):
    return json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _identity(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def outlier_options(options):
    """Effective selective-filter settings; legacy threshold is a sigma multiplier."""
    defaults = {
        "enabled": False,
        "backend": "auto",
        "size": 5,
        "dif": "auto",
        "threshold": 8.0,
        "symmetric": True,
        "threshold_mode": "shared",
    }
    return {**defaults, **options}


def _validate_preparation(prep):
    if prep.get("raw_filter_scope", RAW_FILTER_SCOPE) != RAW_FILTER_SCOPE:
        raise ValueError("raw_filter_scope must be projections_white_dark_after_merge")

    def positive(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and np.isfinite(value)
            and value > 0
        )

    def integer(value, minimum=1, odd=False):
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= minimum
            and (not odd or value % 2 == 1)
        )

    alignment = prep.get("white_alignment")
    if alignment is not None:
        defaults = {"method": "defect_minimum", "projection_index": 0,
                    "half": 180, "smooth_sigma": 5.0, "subpixel": True,
                    "shift_mode": "fourier"}
        if not isinstance(alignment, dict) or set(alignment) - set(defaults) - {"points_yx", "tilt"}:
            raise ValueError("preparation.white_alignment has unsupported options")
        alignment = {**defaults, **alignment}
        points = alignment.get("points_yx")
        if (not isinstance(points, list) or (not points and alignment["method"] != "grid") or any(
            not isinstance(point, list) or len(point) != 2 or any(
                not isinstance(v, (int, float)) or isinstance(v, bool)
                or not np.isfinite(v) or v < 0 for v in point
            ) for point in points
        )):
            raise ValueError("white_alignment.points_yx must be nonempty finite nonnegative [y,x] points")
        if alignment["method"] not in ("defect_minimum", "grid", "patch", "minimum"):
            raise ValueError("Unknown white-field registration method")
        if not isinstance(alignment.get("tilt", False), bool):
            raise ValueError("white_alignment.tilt must be boolean")
        tilt = alignment.get("tilt", False)
        if tilt and alignment["method"] != "grid" and len(points) < 2:
            raise ValueError("Tilt correction needs two or more separated spots or the automatic grid")
        if alignment["shift_mode"] != ("affine" if tilt else "fourier"):
            raise ValueError("Use affine interpolation for tilt and fourier for translation")
        if not integer(alignment["projection_index"], 0):
            raise ValueError("white_alignment.projection_index must be a nonnegative integer")
        if not integer(alignment["half"]) or not positive(alignment["smooth_sigma"]):
            raise ValueError("white_alignment half and smooth_sigma must be positive")
        if not isinstance(alignment["subpixel"], bool):
            raise ValueError("white_alignment.subpixel must be boolean")
        prep["white_alignment"] = alignment

    for stage in ("outliers", "normalized_outliers"):
        supplied = prep[stage]
        if not isinstance(supplied, dict):
            raise ValueError(f"preparation.{stage} must be an object")
        options = outlier_options(supplied)
        unknown = set(supplied) - set(outlier_options({})) - {"method"}
        if unknown:
            raise ValueError(
                f"Unsupported preparation.{stage} options: {sorted(unknown)}"
            )
        if not isinstance(options["enabled"], bool) or not isinstance(
            options["symmetric"], bool
        ):
            raise ValueError(
                f"preparation.{stage}.enabled and symmetric must be booleans"
            )
        if supplied.get("method", "median") != "median":
            raise ValueError(f"preparation.{stage}.method must be median")
        if options["backend"] not in ("auto", "scipy", "opencv", "tomopy"):
            raise ValueError(
                f"preparation.{stage}.backend must be auto, scipy, opencv or tomopy"
            )
        if not integer(options["size"], 3, odd=True):
            raise ValueError(f"preparation.{stage}.size must be an odd integer >= 3")
        if options["backend"] == "opencv" and options["size"] not in (3, 5):
            raise ValueError(f"preparation.{stage}: OpenCV requires size 3 or 5")
        if options["dif"] != "auto" and not positive(options["dif"]):
            raise ValueError(
                f"preparation.{stage}.dif must be auto or positive and finite"
            )
        if not positive(options["threshold"]):
            raise ValueError(
                f"preparation.{stage}.threshold must be positive and finite"
            )
        if options["threshold_mode"] not in ("shared", "per_image"):
            raise ValueError(
                f"preparation.{stage}.threshold_mode must be shared or per_image"
            )

    method, params = prep["reference_method"], prep["reference_params"]
    if method not in ("mad_adaptive", "mad", "mean", "median", "sum", "first", "last"):
        raise ValueError("Unsupported preparation.reference_method")
    if not isinstance(params, dict):
        raise ValueError("preparation.reference_params must be an object")
    common = {"local_window", "scale_floor", "local_std_floor", "chunk_rows"}
    if method == "mad":
        allowed = common | {"clip_sigma"}
    elif method == "mad_adaptive":
        allowed = common | {
            "bright_clip_sigma",
            "dark_clip_sigma",
            "edge_threshold_sigma",
            "instability_ratio",
            "edge_guard_size",
            "noise_sample_stride",
            "noise_factor",
        }
    else:
        allowed = set()
    if set(params) - allowed:
        raise ValueError(
            f"Unsupported reference_params for {method}: {sorted(set(params) - allowed)}"
        )
    for key, value in params.items():
        if key == "noise_factor" and value is None:
            continue
        if key in (
            "local_window",
            "edge_guard_size",
            "noise_sample_stride",
            "chunk_rows",
        ):
            minimum = 3 if key == "local_window" else 1
            valid = integer(
                value, minimum, odd=key in ("local_window", "edge_guard_size")
            )
        else:
            valid = positive(value)
        if not valid:
            raise ValueError(f"preparation.reference_params.{key} is invalid")
    roi = prep["dose_roi"]
    if roi is not None and (
        not isinstance(roi, list)
        or len(roi) != 4
        or not all(integer(x, 0) for x in roi)
        or roi[1] <= roi[0]
        or roi[3] <= roi[2]
    ):
        raise ValueError(
            "preparation.dose_roi must be [row_start,row_stop,col_start,col_stop]"
        )
    ring_options = {
        "none": set(),
        "sorting": {"size", "dim"},
        "vo": {"snr", "la_size", "sm_size", "dim", "ncore", "nchunk"},
        "vo_gpu": {"snr", "la_size", "sm_size", "dim"},
        "fourier_wavelet": {"level", "size", "wavelet_name", "window_name", "sort"},
        "fourier_svd": {"fft_alpha", "notch_width"},
        "bm3d": {
            "mode",
            "sigma_random",
            "patch_size",
            "step_size",
            "search_window",
            "max_matches",
            "batch_size",
            "threshold",
            "streak_sigma_smooth",
            "streak_iterations",
            "sigma_map_smoothing",
            "streak_sigma_scale",
            "psd_width",
            "multiscale",
            "num_scales",
            "filter_strength",
            "debin_iterations",
            "log_domain_input",
            "progress",
            "search_step",
        },
    }
    denoise_options = {
        "none": set(),
        "median": {"size", "mode", "cval", "origin"},
        "bm3d_cpu": {"sigma", "strength", "patch_size", "step_size", "search_window",
                     "max_matches", "threshold", "search_step"},
        "bm3d_gpu": {"sigma", "strength", "chunk_size"},
        "bilateral": {
            "win_size",
            "sigma_color",
            "sigma_spatial",
            "bins",
            "mode",
            "cval",
            "channel_axis",
        },
        "nlm": {
            "patch_size",
            "patch_distance",
            "h",
            "fast_mode",
            "sigma",
            "preserve_range",
            "channel_axis",
        },
    }
    for key, params_key, choices in (
        ("ring_method", "ring", ring_options),
        ("denoise", "denoise_params", denoise_options),
    ):
        method, params = prep[key], prep[params_key]
        if not isinstance(method, str) or method not in choices:
            raise ValueError(f"Unsupported preparation.{key}: {method!r}")
        if not isinstance(params, dict) or set(params) - choices[method]:
            raise ValueError(
                f"Unsupported preparation.{params_key} parameters for {method}"
            )
    if prep["ring"].get("log_domain_input", False):
        raise ValueError("Transmission ring filtering requires log_domain_input=False")
    if prep["denoise_params"].get("channel_axis") is not None:
        raise ValueError("Projection denoising requires channel_axis=None")
    if prep["denoise_params"].get("preserve_range", True) is not True:
        raise ValueError("Projection denoising requires preserve_range=True")
    if prep["denoise"] == "bm3d_gpu":
        from .denoising import validate_denoising

        validate_denoising(prep["denoise"], prep["denoise_params"])


def validate_recipe(recipe):
    """Validate and return a detached, default-filled recipe; never execute it."""
    recipe = _jsonable(recipe)
    if not isinstance(recipe, dict) or recipe.get("schema") != SCHEMA:
        raise ValueError(
            f"Expected recipe schema {SCHEMA!r}; use migrate_recipe for legacy recipes"
        )
    result = default_recipe()
    for key, value in recipe.items():
        if key in result and isinstance(result[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be an object")
            result[key].update(copy.deepcopy(value))
        else:
            result[key] = copy.deepcopy(value)
    # Read workspaces saved during the temporary interpolation implementation,
    # without retaining that removed operation in newly executed recipes.
    result["preparation"].pop("bad_pixels", None)
    optional = {
        "input": {
            "angles_deg",
            "angle_key",
            "angle_scale",
            "angle_offset_deg",
            "angle_unwrap",
        },
        "geometry": {"pixel_height_mm", "center_row", "pitch_deg", "motion_shift_px", "rigid_alignment"},
        "preparation": {"raw_filter_scope"},
        "reconstruction": {"xy_crop", "chunk_mode", "rwls_noise_ratio"},
        "execution": {"gpu_type", "gpu_types"},
    }
    for section in (
        "input",
        "loading",
        "preparation",
        "geometry",
        "reconstruction",
        "execution",
        "output",
    ):
        unknown = (
            set(result[section])
            - set(default_recipe()[section])
            - optional.get(section, set())
        )
        if unknown:
            raise ValueError(f"Unsupported {section} options: {sorted(unknown)}")
    for key in ("projection_files", "white_files", "dark_files"):
        files = result["input"][key]
        if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
            raise ValueError(f"input.{key} must be a list of paths")
    _validate_preparation(result["preparation"])
    if result["preparation"]["outliers"]["enabled"]:
        result["preparation"]["raw_filter_scope"] = RAW_FILTER_SCOPE
    else:
        result["preparation"].pop("raw_filter_scope", None)
    loading = result["loading"]
    if loading["reader"] != TIFF_READER:
        raise ValueError(f"loading.reader must be {TIFF_READER}")

    def positive_int(value):
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    if not positive_int(loading["stride"]):
        raise ValueError("loading.stride must be a positive integer")
    if (
        not isinstance(loading["binning"], list)
        or len(loading["binning"]) != 2
        or not all(positive_int(x) for x in loading["binning"])
    ):
        raise ValueError("loading.binning must contain two positive integers")
    if loading["max_projections"] is not None and not positive_int(
        loading["max_projections"]
    ):
        raise ValueError("loading.max_projections must be null or positive")
    for key, size in (("crop", 4),):
        value = loading[key]
        if value is not None and (
            not isinstance(value, list)
            or len(value) != size
            or not all(
                isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in value
            )
            or value[1] <= value[0]
            or value[3] <= value[2]
        ):
            raise ValueError(
                "loading.crop must be [row_start,row_stop,col_start,col_stop]"
            )
    angles = result["input"].get("angles_deg")
    if angles is not None and (
        not isinstance(angles, list)
        or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)
            for x in angles
        )
    ):
        raise ValueError("input.angles_deg must be finite numeric angles")
    angle_key = result["input"].get("angle_key", "auto")
    if angle_key not in ("auto", *ANGLE_FIELDS) and not is_selector(angle_key):
        raise ValueError("input.angle_key must be auto or a recognized rotation field")
    if not isinstance(result["input"].get("angle_unwrap", False), bool):
        raise ValueError("input.angle_unwrap must be a boolean")
    for key, default in (("angle_scale", 1.0), ("angle_offset_deg", 0.0)):
        value = result["input"].get(key, default)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not np.isfinite(value)
            or (key == "angle_scale" and value == 0)
        ):
            raise ValueError(
                f"input.{key} must be finite"
                + (" and nonzero" if key == "angle_scale" else "")
            )
    geometry = result["geometry"]
    geometry["estimator"] = {
        "Multi-pair consensus": "consensus",
        "Phase correlation": "phase_correlation",
        "Vo Fourier consistency": "vo",
        "Learned center picker": "learned",
    }.get(geometry["estimator"], geometry["estimator"])
    if "rigid_alignment" in geometry:
        from .rigid_geometry import validate_alignment
        validate_alignment(geometry["rigid_alignment"])
        if "motion_shift_px" in geometry:
            raise ValueError("Use one motion model per reconstruction")
    if "motion_shift_px" in geometry:
        shifts = geometry["motion_shift_px"]
        if (not isinstance(shifts, list) or not shifts or
                any(type(x) not in (float, int) or not np.isfinite(x) for x in shifts)):
            raise ValueError("Expected finite horizontal shifts in detector pixels")
    if geometry["correction"] not in ("model", "resample"):
        raise ValueError("geometry.correction must be model or resample")
    for key in ("roll_deg", "pixel_size_mm", "pixel_height_mm", "center_row"):
        if key not in geometry:
            continue
        if (
            not isinstance(geometry[key], (int, float))
            or isinstance(geometry[key], bool)
            or not np.isfinite(geometry[key])
        ):
            raise ValueError(f"geometry.{key} must be finite")
    if geometry["pixel_size_mm"] <= 0:
        raise ValueError("geometry.pixel_size_mm must be positive")
    if geometry.get("pixel_height_mm", geometry["pixel_size_mm"]) <= 0:
        raise ValueError("geometry.pixel_height_mm must be positive")
    if abs(geometry["roll_deg"]) >= 90:
        raise ValueError("geometry.roll_deg must be between -90 and 90 degrees")
    if geometry.get("pitch_deg", 0) != 0:
        raise ValueError("Out-of-plane geometry.pitch_deg is not supported")
    if geometry["estimator"] not in ("consensus", "phase_correlation", "vo", "learned", "leap"):
        raise ValueError("Unsupported geometry.estimator")
    if geometry["estimator"] == "learned" and geometry["center"] is None:
        raise ValueError("A learned estimate requires an explicit center from a scored candidate sweep")
    if geometry["estimator"] == "leap" and geometry["center"] is None:
        raise ValueError("Supply the measured center from the LEAP conjugate-ray calibration")
    if geometry["center"] is not None and (
        not isinstance(geometry["center"], (int, float))
        or isinstance(geometry["center"], bool)
        or not np.isfinite(geometry["center"])
    ):
        raise ValueError("geometry.center must be null or finite")
    recon = result["reconstruction"]
    methods = {
        "leap": ("FBP", "RWLS", "RWLS + TV", "SIRT", "MLTR", "ASDPOCS"),
        "tomopy": (
            "gridrec",
            "fbp",
            "sirt",
            "art",
            "bart",
            "mlem",
            "osem",
            "ospml_hybrid",
            "ospml_quad",
            "pml_hybrid",
            "pml_quad",
            "tv",
            "grad",
            "tikh",
        ),
    }
    backend = recon["backend"]
    if not isinstance(backend, str) or backend.lower() not in methods:
        raise ValueError(
            "reconstruction.backend must be leap or tomopy; TomoCuPy execution is unavailable"
        )
    backend = backend.lower()
    method = recon["method"]
    supported = methods[backend]
    if (
        not isinstance(method, str)
        or (method.upper() if backend == "leap" else method.lower()) not in supported
    ):
        raise ValueError(f"Unsupported reconstruction.method {method!r} for {backend}")
    if recon["preconditioner"] not in (None, "NONE", "SQS", "RAMP", "SARR"):
        raise ValueError("Unsupported reconstruction.preconditioner")
    mode = recon.get("chunk_mode", "independent")
    if mode not in ("independent", "grouped", "global"):
        raise ValueError("reconstruction.chunk_mode must be independent, grouped or global")
    if mode == "independent":
        # Preserve the identity of existing independent checkpoints.
        recon.pop("chunk_mode", None)
    elif backend != "leap" or method.upper() == "FBP":
        raise ValueError("Shared chunk modes require an iterative LEAP method")
    if "rwls_noise_ratio" in recon:
        ratio = recon["rwls_noise_ratio"]
        if (backend != "leap" or not method.upper().startswith("RWLS")
                or isinstance(ratio, bool) or not isinstance(ratio, (float, int))
                or not np.isfinite(ratio) or ratio < 0):
            raise ValueError("rwls_noise_ratio requires LEAP RWLS and a finite nonnegative ratio")
        if min(len(result["input"][key]) for key in ("white_files", "dark_files")) < 3:
            raise ValueError("Reference weighting requires at least three whites and three darks")
    regularization = recon["regularization"]
    if not isinstance(regularization, dict) or set(regularization) - {"beta", "delta"}:
        raise ValueError("reconstruction.regularization supports beta and delta only")
    for key, value in regularization.items():
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"reconstruction.regularization.{key} must be positive and finite"
            )
    if regularization and (backend != "leap" or method.upper() in ("FBP", "SIRT")):
        raise ValueError(
            "Selected reconstruction method does not support regularization"
        )
    from .execution import _resources

    _resources(result["execution"])
    for key in ("chunk_size", "num_iter"):
        if not positive_int(recon[key]):
            raise ValueError(f"reconstruction.{key} must be positive")
    if (
        not isinstance(recon["pad_each"], int)
        or isinstance(recon["pad_each"], bool)
        or recon["pad_each"] < 0
    ):
        raise ValueError("reconstruction.pad_each must be nonnegative")
    z_range = recon["z_range"]
    if z_range is not None and (
        not isinstance(z_range, list)
        or len(z_range) != 2
        or not all(
            isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in z_range
        )
        or z_range[1] <= z_range[0]
    ):
        raise ValueError("reconstruction.z_range must be [start,stop] or null")
    xy_crop = recon.get("xy_crop")
    if xy_crop is None:
        recon.pop("xy_crop", None)
    elif (not isinstance(xy_crop, list) or len(xy_crop) != 4
          or any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in xy_crop)
          or xy_crop[0] >= xy_crop[1] or xy_crop[2] >= xy_crop[3]):
        raise ValueError("reconstruction.xy_crop must be [y_start,y_stop,x_start,x_stop]")
    canonical_json(
        result
    )  # Reject NaN and unserializable settings before a run starts.
    return result


def load_recipe(path):
    with Path(path).open(encoding="utf-8") as stream:
        return validate_recipe(json.load(stream))


def save_recipe(recipe, path):
    """Atomically save a validated recipe."""
    recipe = validate_recipe(recipe)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(
            json.dumps(recipe, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def scientific_recipe_hash(recipe):
    """Hash scientific settings, including ordered file selection, excluding scheduling."""
    recipe = validate_recipe(recipe)
    scientific = {
        key: recipe[key]
        for key in (
            "schema",
            "input",
            "loading",
            "preparation",
            "geometry",
            "reconstruction",
        )
    }
    return _identity(scientific)


def freeze_recipe(recipe):
    """Return a deeply immutable, validated run request."""

    def freeze(value):
        if isinstance(value, dict):
            return MappingProxyType({key: freeze(item) for key, item in value.items()})
        if isinstance(value, list):
            return tuple(freeze(item) for item in value)
        return value

    return freeze(validate_recipe(recipe))


_SOURCE_HASHES = {}
# Stage arrays whose SHA-256 this process computed or verified, keyed by the
# completion record and array metadata files. Checkpoints are immutable.
_VERIFIED_STAGES = {}


# Like Git's racy-index rule: metadata is trusted only for files last changed
# at least this long before the hash was recorded, so a rewrite within one
# filesystem timestamp tick can never reuse a stale digest.
_RACY_NS = 1_000_000_000


def _stage_stamp(path, manifest):
    """Metadata of every stage file. Any chunk rewrite changes its ctime."""
    if path.is_file():
        info = path.stat()
        return (manifest["identity"], ((path.name, info.st_ino, info.st_size,
                                        info.st_mtime_ns, info.st_ctime_ns),))
    stamps = []
    for root, _dirs, names in os.walk(path):
        for name in names:
            info = os.stat(os.path.join(root, name))
            stamps.append((os.path.relpath(os.path.join(root, name), path),
                           info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return (manifest["identity"], tuple(sorted(stamps)))


def _trusted_stamp(recorded, current):
    if recorded is None or recorded[0] != current:
        return False
    if recorded[1] is None:
        return True
    newest = max((max(entry[3], entry[4]) for entry in current[1]), default=0)
    return newest < recorded[1] - _RACY_NS


def _remember_stage(path, stamp, recorded_ns):
    _VERIFIED_STAGES[str(path.resolve())] = (stamp, recorded_ns)


def source_identity(paths, cancel_event=None, block_bytes=8 * 1024 * 1024):
    """Stream source hashes and compare file metadata for concurrent changes."""
    def snapshot(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    sources = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        before = path.stat()
        started = time.time_ns()
        cached = _SOURCE_HASHES.get((str(path), snapshot(before)))
        if cached is not None and max(before.st_mtime_ns, before.st_ctime_ns) < cached[1] - _RACY_NS:
            _check_cancel(cancel_event)
            cached = cached[0]
            sources.append(dict(cached))
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(block_bytes):
                _check_cancel(cancel_event)
                digest.update(block)
        after = path.stat()
        if snapshot(before) != snapshot(after):
            raise RuntimeError(f"Source changed while hashing: {path}")
        record = {
            "path": str(path),
            "size": after.st_size,
            "mtime_ns": after.st_mtime_ns,
            "sha256": digest.hexdigest(),
        }
        # Same inode, size, mtime and ctime: an in-place edit would change ctime.
        _SOURCE_HASHES[(str(path), snapshot(after))] = (dict(record), started)
        sources.append(record)
    return {
        "schema": "neutron-imaging-tools/sources-v1",
        "files": sources,
        "identity": _identity(sources),
    }


def migrate_recipe(recipe):
    """Explicitly migrate supported old recipes without executing them.

    GUI-specific flat settings are retained under ``legacy`` for human review.
    Ambiguous GUI file selections must be filled in before running.
    """
    if recipe.get("schema") == SCHEMA:
        return validate_recipe(recipe)
    schema = recipe.get("schema", recipe.get("format"))
    if schema not in (
        "tomography-recipe-v1",
        "neutron-imaging-gui/tomography-recipe-v1",
    ):
        raise ValueError(f"Unsupported legacy recipe schema: {schema!r}")
    migrated = default_recipe()
    for section in (
        "input",
        "loading",
        "preparation",
        "geometry",
        "reconstruction",
        "execution",
        "output",
    ):
        if isinstance(recipe.get(section), dict):
            migrated[section].update(copy.deepcopy(recipe[section]))
    old_loading = recipe.get("loading", {})
    migrated["loading"]["stride"] = old_loading.get(
        "stride", old_loading.get("skip_files", 1)
    )
    migrated["loading"]["max_projections"] = old_loading.get(
        "max_projections", old_loading.get("max_files")
    )
    old_geometry = recipe.get("geometry", {})
    migrated["geometry"]["center"] = old_geometry.get(
        "center", old_geometry.get("center_col")
    )
    migrated["geometry"]["roll_deg"] = old_geometry.get(
        "roll_deg", old_geometry.get("tilt_degrees") or 0.0
    )
    migrated["geometry"]["pixel_size_mm"] = old_geometry.get("pixel_size_mm") or 0.05
    old_prep = recipe.get("preparation", {})
    if "outlier" in old_prep and "outliers" not in old_prep:
        migrated["preparation"]["outliers"] = {
            "enabled": True,
            **copy.deepcopy(old_prep["outlier"]),
        }
    if old_prep.get("dose", {}).get("enabled"):
        migrated["preparation"]["dose_roi"] = copy.deepcopy(old_prep["dose"]["roi"])
    if old_prep.get("stripe", {}).get("enabled"):
        migrated["preparation"].update(
            ring_method="vo",
            ring={
                key: value
                for key, value in old_prep["stripe"].items()
                if key not in ("enabled", "sizes_are_binned")
            },
        )
    volume = recipe.get("volume", {})
    for key in ("chunk_size", "pad_each", "z_range"):
        if key in volume:
            migrated["reconstruction"][key] = copy.deepcopy(volume[key])
    migrated["output"]["directory"] = volume.get("output_dir") or recipe.get(
        "paths", {}
    ).get("local", {}).get("output_dir", "")
    migrated["legacy"] = copy.deepcopy(recipe)
    migrated["migration"] = {"source_schema": schema, "review_required": True}
    # Legacy aliases are consumed above, never passed through as silently
    # ignored scientific controls in a canonical recipe.
    for section, aliases in {
        "loading": ("skip_files", "max_files"),
        "geometry": ("center_col", "tilt_degrees"),
        "preparation": ("outlier", "dose", "stripe"),
    }.items():
        for key in aliases:
            migrated[section].pop(key, None)
    return validate_recipe(migrated)


def _check_cancel(event):
    if event is not None and event.is_set():
        raise InterruptedError("Workflow canceled")


def _zarr():
    try:
        import zarr
        from zarr.codecs import ZstdCodec
    except ImportError as exc:
        raise ImportError(
            "Zarr v3 checkpoints require zarr>=3; install neutron-imaging-tools[workflow]"
        ) from exc
    if int(zarr.__version__.split(".")[0]) < 3:
        raise ImportError("Zarr v3 checkpoints require zarr>=3")
    return zarr, ZstdCodec


def _chunks(shape, dtype):
    if not shape:
        return ()
    chunks = [max(1, int(size)) for size in shape]
    if len(chunks) >= 3:
        chunks[0] = min(chunks[0], 8)
    while np.prod(chunks) * np.dtype(dtype).itemsize > 4 * 1024 * 1024:
        axis = int(np.argmax(chunks))
        chunks[axis] = max(1, (chunks[axis] + 1) // 2)
    return tuple(chunks)


def _sharded_checkpoint_spec(shape, dtype, chunks, max_bytes, *, max_shard_rows=None, one_plane=False):
    tile_bytes = prod(chunks) * np.dtype(dtype).itemsize
    remaining = max(1, max_bytes // tile_bytes)
    counts = [-(-length // tile) for length, tile in zip(shape, chunks)]
    if max_shard_rows is not None:
        counts[1] = min(counts[1], max(1, max_shard_rows // chunks[1]))
    if one_plane:
        counts[0] = 1
    shard_shape = list(chunks)
    # Favor complete rows before joining row bands or adjacent planes.
    for axis in (2, 1, 0):
        tiles = min(counts[axis], remaining)
        shard_shape[axis] *= tiles
        remaining //= tiles
    shards = tuple(shard_shape)
    return {
        "shape": shape,
        "dtype": dtype,
        "chunks": chunks,
        "shards": shards if shards != chunks else None,
        # Flat keys avoid allocating directories for each plane and row band.
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "."}},
    }


def plane_checkpoint_spec(shape, dtype, chunks, *, max_shard_rows=None):
    """Pack small read tiles into shards confined to an independently written plane."""
    return _sharded_checkpoint_spec(
        shape, dtype, chunks, 4 * 1024**2, max_shard_rows=max_shard_rows, one_plane=True,
    )


def slab_checkpoint_spec(shape, dtype):
    """Pack a completed restart slab using at most 16 MiB of raw tiles per shard."""
    return _sharded_checkpoint_spec(shape, dtype, _chunks(shape, dtype), 16 * 1024**2)


def volume_checkpoint_spec(shape, dtype, *, max_shard_bytes=16 * 1024**2):
    """Tile a finished volume for orthogonal viewing, with bounded shard writes."""
    chunks = tuple(min(length, limit) for length, limit in zip(shape, (4, 128, 128)))
    depth, rows, columns = chunks
    capacity = max(1, max_shard_bytes // (prod(chunks) * np.dtype(dtype).itemsize))
    across = min(8, -(-shape[2] // columns), capacity)
    down = min(8, -(-shape[1] // rows), capacity // across)
    shards = (depth, down * rows, across * columns)
    return {
        "shape": shape,
        "dtype": dtype,
        "chunks": chunks,
        "shards": shards if shards != chunks else None,
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "."}},
    }


def _dimension_names(key, spec):
    names = spec.get("dimension_names", spec.get("dimensions"))
    if names is None:
        known = {
            "projections": ("angle", "row", "column"),
            "angles_deg": ("angle",),
            "white": ("row", "column"),
            "dark": ("row", "column"),
            "valid": ("row", "column"),
            "invalid": ("row", "column"),
            "volume": ("z", "y", "x"),
            "slices": ("slice", "y", "x"),
        }
        names = known.get(key)
        if names is None or len(names) != len(spec["shape"]):
            names = tuple(f"dim_{index}" for index in range(len(spec["shape"])))
    if len(names) != len(spec["shape"]) or any(
        not isinstance(name, str) or not name for name in names
    ):
        raise ValueError(f"Invalid dimension_names for array {key!r}")
    return tuple(names)


_HASH_BLOCK_BYTES = 8 * 1024 * 1024
_ARCHIVE_SUFFIX = ".zarr.zip"


def volume_read_array(array):
    """Limit the extra bytes fetched between requested chunks in volume archives."""
    store = getattr(array, "store", None)
    if store is None:
        return array
    from zarr import config
    from zarr.storage import ZipStore

    if isinstance(store, ZipStore) and config.get("array.sharding_coalesce_max_gap_bytes", None) is not None:
        return array.with_config({"sharding_coalesce_max_gap_bytes": 64 * 1024})
    return array


def _array_hash(array, cancel_event=None, *, align_chunks=False):
    digest = hashlib.sha256()
    if not array.shape:
        digest.update(np.asarray(array[...]).tobytes(order="C"))
    else:
        axis = 0
        block_bytes = array.dtype.itemsize * int(np.prod(array.shape[1:], dtype=object))
        byte_budget = 64 * 1024**2 if align_chunks else _HASH_BLOCK_BYTES
        depth = getattr(array, "chunks", (1,))[0] if align_chunks else 1
        if depth > 1 and block_bytes * depth <= byte_budget:
            # Hash full aligned slabs in C order so neighboring planes do not
            # repeatedly decode the same chunks. Keep the working read bounded.
            for start in range(0, array.shape[0], depth):
                _check_cancel(cancel_event)
                slab = np.ascontiguousarray(array[start : start + depth])
                if slab.size:
                    digest.update(memoryview(slab).cast("B"))
            return digest.hexdigest()
        # Preserve the original C-order digest while reducing the read size
        # for arrays whose first-axis slices are larger than the target block.
        while block_bytes > byte_budget and axis < len(array.shape) - 1:
            axis += 1
            block_bytes //= array.shape[axis]
        step = max(1, byte_budget // max(1, block_bytes))
        for prefix in np.ndindex(array.shape[:axis]):
            for start in range(0, array.shape[axis], step):
                _check_cancel(cancel_event)
                block = np.ascontiguousarray(array[(*prefix, slice(start, start + step))])
                if block.size:
                    digest.update(memoryview(block).cast("B"))
    return digest.hexdigest()


def _selection_box(selection, shape):
    """Normalize rectangular block writes and return their exact covered box."""
    items = list(selection if isinstance(selection, tuple) else (selection,))
    ellipses = [index for index, item in enumerate(items) if item is Ellipsis]
    if len(ellipses) > 1:
        raise ValueError("Only one ellipsis is allowed")
    if ellipses:
        index = ellipses[0]
        items[index : index + 1] = [slice(None)] * (len(shape) - len(items) + 1)
    items += [slice(None)] * (len(shape) - len(items))
    if len(items) != len(shape):
        raise ValueError("Block selection dimensionality mismatch")
    box, data_shape = [], []
    for item, length in zip(items, shape):
        if isinstance(item, (int, np.integer)):
            index = int(item) + (length if item < 0 else 0)
            if not 0 <= index < length:
                raise IndexError("Block index out of bounds")
            box.append((index, index + 1))
        elif isinstance(item, slice):
            start, stop, step = item.indices(length)
            if step != 1:
                raise ValueError("Checkpoint blocks require contiguous slices")
            box.append((start, max(start, stop)))
            data_shape.append(max(0, stop - start))
        else:
            raise ValueError("Checkpoint blocks require integer or slice indexing")
    return tuple(box), tuple(data_shape)


def _covered_volume(boxes, dimensions):
    if not boxes:
        return 0
    if dimensions == 0:
        return 1
    bounds = sorted({point for box in boxes for point in box[0]})
    volume = 0
    for low, high in zip(bounds, bounds[1:]):
        if high > low:
            active = [
                box[1:] for box in boxes if box[0][0] <= low and box[0][1] >= high
            ]
            volume += (high - low) * _covered_volume(active, dimensions - 1)
    return volume


def _write_once_zip(path):
    from zarr.storage import ZipStore

    class UnpublishedZipStore(ZipStore):
        """Keep mutable root metadata in memory until this archive is complete."""

        root_metadata = None

        async def get(self, key, prototype, byte_range=None):
            if key == "zarr.json" and byte_range is None:
                return self.root_metadata
            return await super().get(key, prototype, byte_range)

        async def exists(self, key):
            if key == "zarr.json":
                return self.root_metadata is not None
            return await super().exists(key)

        async def set(self, key, value):
            if key == "zarr.json":
                self.root_metadata = value
            else:
                if await super().exists(key):
                    raise ValueError(f"Archive member {key!r} has already been written")
                await super().set(key, value)

        async def set_if_not_exists(self, key, value):
            if not await self.exists(key):
                await self.set(key, value)

    return UnpublishedZipStore(path, mode="x", compression=ZIP_STORED, allowZip64=True)


class StageStore:
    """Local-filesystem checkpoint store; existing completed stages are immutable."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def directory_path(self, name):
        if (
            not isinstance(name, str)
            or not name
            or name.startswith(".")
            or Path(name).name != name
            or name in (".", "..")
        ):
            raise ValueError("Stage name must be a single non-hidden path component")
        return self.root / name

    def archive_path(self, name):
        directory = self.directory_path(name)
        return directory.with_name(directory.name + _ARCHIVE_SUFFIX)

    def stage_path(self, name):
        archive = self.archive_path(name)
        return archive if archive.is_file() else self.directory_path(name)

    def stage_mtime_ns(self, name):
        path = self.stage_path(name)
        return (path if path.is_file() else path / "complete.json").stat().st_mtime_ns

    def create_stage(self, name, arrays, metadata, parent=None, cancel_event=None, *, archive=False):
        return StageWriter(self, name, arrays, metadata, parent, cancel_event, archive=archive)

    def write_stage(self, name, arrays, metadata, parent=None, cancel_event=None):
        specifications = {
            key: {"shape": np.asarray(value).shape, "dtype": np.asarray(value).dtype}
            for key, value in arrays.items()
        }
        writer = self.create_stage(name, specifications, metadata, parent, cancel_event)
        try:
            for key, value in arrays.items():
                writer.write_block(key, Ellipsis, value)
            return writer.finalize()
        except BaseException:
            writer.abort()
            raise

    @staticmethod
    def _read_metadata(path, name, *, inventory=False):
        names = None
        storage = {}
        try:
            if path.is_file():
                with ZipFile(path) as archive:
                    manifest = json.loads(archive.read("complete.json"))
                    if inventory:
                        keys = archive.namelist()
                        names = {
                            key.split("/", 1)[0]
                            for key in keys if key.count("/") == 1 and key.endswith("/zarr.json")
                        }
                        if "storage.json" in keys:
                            storage = json.loads(archive.read("storage.json"))
            else:
                manifest = json.loads((path / "complete.json").read_text(encoding="utf-8"))
                if inventory:
                    names = {
                        child.name for child in path.iterdir()
                        if child.is_dir() and (child / "zarr.json").is_file()
                    }
        except (OSError, ValueError, KeyError, BadZipFile) as exc:
            raise ValueError(f"Stage {name!r} has no valid completion record") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != STAGE_SCHEMA
            or manifest.get("complete") is not True
            or not isinstance(manifest.get("arrays"), dict)
            or not {"parent", "metadata"} <= manifest.keys()
        ):
            raise ValueError(f"Invalid stage completion record: {name}")
        payload = {
            key: manifest[key] for key in ("schema", "metadata", "parent", "arrays")
        }
        if _identity(payload) != manifest.get("identity"):
            raise ValueError(f"Stage manifest identity mismatch: {name}")
        if not isinstance(storage, dict) or storage.keys() - manifest["arrays"].keys():
            raise ValueError(f"Stage {name!r} has invalid storage metadata")
        return manifest, names, storage

    def manifest(self, name):
        return self._read_metadata(self.stage_path(name), name)[0]

    def open_stage(
        self, name, *, verify_data=False, expected_metadata=None, parent=None
    ):
        return self._open_stage(
            self.stage_path(name), name, verify_data=verify_data,
            expected_metadata=expected_metadata, parent=parent,
        )

    def _open_stage(
        self, path, name, *, verify_data=False, expected_metadata=None, parent=None,
        cancel_event=None,
    ):
        manifest, names, storage = self._read_metadata(path, name, inventory=True)
        if expected_metadata is not None and canonical_json(
            manifest["metadata"]
        ) != canonical_json(expected_metadata):
            raise ValueError(f"Stage {name!r} settings/source identity mismatch")
        if parent is not None and manifest["parent"] != self._parent_identity(parent):
            raise ValueError(f"Stage {name!r} parent identity mismatch")
        if names != set(manifest["arrays"]):
            raise ValueError(f"Stage {name!r} array inventory mismatch")
        zarr, _ = _zarr()
        archive = None
        if path.is_file():
            from zarr.storage import ZipStore

            archive = ZipStore(path, mode="r")
        try:
            group = zarr.open_group(archive if archive is not None else str(path), mode="r", zarr_format=3)
            self._validate_group(group, path, name, manifest, storage, verify_data, cancel_event)
            return group
        except BaseException:
            if archive is not None:
                archive.close()
            raise

    @staticmethod
    def _validate_group(group, path, name, manifest, storage, verify_data, cancel_event):
        if (
            group.attrs.get("identity") != manifest["identity"]
            or group.attrs.get("schema") != STAGE_SCHEMA
            or group.attrs.get("complete") is not True
            or group.attrs.get("parent") != manifest["parent"]
            or canonical_json(group.attrs.get("metadata"))
            != canonical_json(manifest["metadata"])
        ):
            raise ValueError(f"Stage {name!r} metadata mismatch")
        for key, spec in manifest["arrays"].items():
            array = group[key]
            # Repacked archives keep their original scientific manifest and
            # record a changed physical layout separately.
            layout = storage.get(key, spec)
            if not isinstance(layout, dict) or "chunks" not in layout:
                raise ValueError(f"Stage {name!r} array {key!r} has invalid storage metadata")
            if (
                list(array.shape) != spec["shape"]
                or array.dtype.str != spec["dtype"]
                or _jsonable(array.chunks) != layout["chunks"]
                or ("shards" in layout and _jsonable(array.shards) != layout["shards"])
            ):
                raise ValueError(f"Stage {name!r} array {key!r} shape/dtype mismatch")
            if (
                "dimension_names" in spec
                and list(array.metadata.dimension_names or ())
                != spec["dimension_names"]
            ):
                raise ValueError(f"Stage {name!r} array {key!r} dimensions mismatch")
        if verify_data:
            stamp = _stage_stamp(path, manifest)
            if not _trusted_stamp(_VERIFIED_STAGES.get(str(path.resolve())), stamp):
                started = time.time_ns()
                for key, spec in manifest["arrays"].items():
                    array = group[key]
                    if key == "volume":
                        array = volume_read_array(array)
                    if _array_hash(array, cancel_event, align_chunks=path.is_file()) != spec["sha256"]:
                        raise ValueError(f"Stage {name!r} array {key!r} checksum mismatch")
                _remember_stage(path, stamp, started)

    def archive_stage(self, name, *, cancel_event=None):
        """Publish a verified single-file copy of a completed directory stage."""
        _check_cancel(cancel_event)
        archive = self.archive_path(name)
        if archive.is_file():
            self._open_stage(archive, name, verify_data=True, cancel_event=cancel_event).store.close()
            return archive
        source = self.directory_path(name)
        manifest, _, _ = self._read_metadata(source, name)
        return self._publish_archive(name, source, manifest, cancel_event)

    def _publish_archive(self, name, source, manifest, cancel_event):
        temporary = self.root / f".{name}.{uuid.uuid4().hex}.incomplete.zip"
        try:
            with ZipFile(temporary, mode="x", compression=ZIP_STORED, allowZip64=True) as output:
                for file in sorted(source.rglob("*")):
                    if file.is_file():
                        _check_cancel(cancel_event)
                        output.write(file, file.relative_to(source).as_posix())
            self._open_stage(temporary, name, verify_data=True, cancel_event=cancel_event).store.close()
            completed = (source / "complete.json").stat().st_mtime_ns
            return self._commit_archive(name, temporary, manifest, completed, cancel_event)
        finally:
            temporary.unlink(missing_ok=True)
            _VERIFIED_STAGES.pop(str(temporary.resolve()), None)

    def _commit_archive(self, name, temporary, manifest, completed, cancel_event):
        archive = self.archive_path(name)
        os.utime(temporary, ns=(completed, completed))
        # Windows requires write access to flush a file handle.
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        _check_cancel(cancel_event)
        # The archive is complete and closed before the final name becomes
        # visible. A hard link fails if another writer published first.
        os.link(temporary, archive)
        temporary.unlink()
        try:
            _remember_stage(archive, _stage_stamp(archive, manifest), None)
        except OSError:
            pass
        return archive

    def _parent_identity(self, parent):
        if parent is None:
            return None
        if isinstance(parent, dict):
            return parent["identity"]
        if isinstance(parent, str) and self.stage_path(parent).exists():
            return self.manifest(parent)["identity"]
        return str(parent)

    def list_stages(self):
        result = []
        names = {
            path.name.removesuffix(_ARCHIVE_SUFFIX) if path.is_file() else path.name
            for path in self.root.iterdir()
            if not path.name.startswith(".")
            and (path.is_dir() or (path.is_file() and path.name.endswith(_ARCHIVE_SUFFIX)))
        }
        for name in sorted(names):
            try:
                manifest = self.manifest(name)
            except ValueError:
                continue
            result.append({"name": name, "path": str(self.stage_path(name)), **manifest})
        return result


class StageWriter:
    """Write slices into an unpublished checkpoint, then atomically commit it."""

    def __init__(self, store, name, arrays, metadata, parent, cancel_event, *, archive=False):
        self.store, self.name, self.cancel_event = store, name, cancel_event
        self.archive = archive
        existing = store.stage_path(name)
        if existing.exists():
            raise FileExistsError(f"Checkpoint already exists: {existing}")
        self.path = store.archive_path(name) if archive else existing
        self.metadata = _jsonable(metadata)
        canonical_json(self.metadata)
        self.parent = store._parent_identity(parent)
        suffix = ".incomplete.zip" if archive else ".incomplete"
        self.temporary_path = store.root / f".{name}.{uuid.uuid4().hex}{suffix}"
        self._closed = False
        self._written = {}
        self._array_names = tuple(arrays)
        self._zip = _write_once_zip(self.temporary_path) if archive else None
        try:
            self._initialize(arrays)
        except BaseException:
            self.abort()
            raise

    def _create_group(self, zarr):
        return zarr.open_group(str(self.temporary_path), mode="w", zarr_format=3)

    def _initialize(self, arrays):
        zarr, ZstdCodec = _zarr()
        if self._zip is not None:
            self.group = zarr.open_group(self._zip, mode="a", zarr_format=3)
        else:
            self.group = self._create_group(zarr)
        self.arrays = self.group
        self.group.attrs.update(
            {
                "schema": STAGE_SCHEMA,
                "metadata": self.metadata,
                "parent": self.parent,
                "complete": False,
            }
        )
        try:
            from zarr.codecs import Crc32cCodec

            compressors = [ZstdCodec(level=3), Crc32cCodec()]
        except ImportError:
            compressors = [ZstdCodec(level=3)]
        for key, spec in arrays.items():
            if "/" in key or not key or key.startswith("."):
                raise ValueError("Array names must be single path components")
            shape = tuple(spec["shape"])
            dtype = np.dtype(spec["dtype"])
            if dtype.hasobject:
                raise ValueError(
                    "Object arrays are not supported for lossless scientific checkpoints"
                )
            self.group.create_array(
                key,
                shape=shape,
                dtype=dtype,
                chunks=tuple(spec.get("chunks", _chunks(shape, dtype))),
                dimension_names=_dimension_names(key, spec),
                compressors=compressors,
                # Equal-to-fill chunk elision can discard the
                # sign bit of arrays containing only -0.0.
                config={"write_empty_chunks": True},
                **{option: spec[option] for option in ("shards", "chunk_key_encoding") if option in spec},
            )

    def write_block(self, key, selection, data):
        if self._closed:
            raise RuntimeError("Stage writer is closed")
        _check_cancel(self.cancel_event)
        array = self.group[key]
        data = np.asarray(data)
        if data.dtype != array.dtype:
            raise TypeError(
                f"Block dtype {data.dtype} does not match checkpoint dtype {array.dtype}"
            )
        box, expected_shape = _selection_box(selection, array.shape)
        if data.shape != expected_shape:
            raise ValueError(
                f"Block shape {data.shape} does not match selection {expected_shape}"
            )
        if self.archive:
            storage = array.shards or array.chunks
            if any(lo % tile or (hi != length and hi % tile)
                   for (lo, hi), tile, length in zip(box, storage, array.shape)):
                raise ValueError("Archive blocks must cover whole shards or chunks")
            if any(all(max(lo, old_lo) < min(hi, old_hi)
                       for (lo, hi), (old_lo, old_hi) in zip(box, previous))
                   for previous in self._written.get(key, ())):
                raise ValueError("Archive blocks must not overlap")
        array[selection] = data
        self._written.setdefault(key, []).append(box)

    def finalize(self):
        if self._closed:
            raise RuntimeError("Stage writer is closed")
        _check_cancel(self.cancel_event)
        arrays = {}
        for key in self._array_names:
            if key not in self._written:
                raise ValueError(f"Array {key!r} has not been written")
            array = self.group[key]
            if _covered_volume(self._written[key], len(array.shape)) != int(
                np.prod(array.shape)
            ):
                raise ValueError(f"Array {key!r} has unwritten regions")
            arrays[key] = {
                "shape": list(array.shape),
                "dtype": array.dtype.str,
                "chunks": list(array.chunks),
                "dimension_names": list(array.metadata.dimension_names or ()),
                "sha256": _array_hash(array, self.cancel_event, align_chunks=self.archive),
            }
        manifest = {
            "schema": STAGE_SCHEMA,
            "metadata": self.metadata,
            "parent": self.parent,
            "arrays": arrays,
        }
        manifest["identity"] = _identity(manifest)
        manifest["complete"] = True
        self.group.attrs.update({"identity": manifest["identity"], "complete": True})
        return self._publish(manifest)

    def _publish(self, manifest):
        record = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        if self.archive:
            self._zip.close()
            with ZipFile(self.temporary_path, mode="a", compression=ZIP_STORED, allowZip64=True) as output:
                output.writestr("zarr.json", self._zip.root_metadata.to_bytes())
                output.writestr("complete.json", record)
            # Payloads were hashed by reading them back from this archive.
            # Reopen the closed ZIP to validate the final root and manifest.
            self.store._open_stage(self.temporary_path, self.name).store.close()
        else:
            with (self.temporary_path / "complete.json").open("w", encoding="utf-8") as stream:
                stream.write(record)
                stream.flush()
                os.fsync(stream.fileno())
        _check_cancel(self.cancel_event)
        existing = self.store.stage_path(self.name)
        if existing.exists():
            raise FileExistsError(f"Checkpoint already exists: {existing}")
        if self.archive:
            self.store._commit_archive(self.name, self.temporary_path, manifest, time.time_ns(), self.cancel_event)
        else:
            os.rename(self.temporary_path, self.path)
        self._closed = True
        if not self.archive:
            try:
                # This writer made every chunk write before hashing began, under the
                # run lock, so its own digest is authoritative for this exact stamp.
                _remember_stage(self.path, _stage_stamp(self.path, manifest), None)
            except OSError:
                pass
        return self.path

    def abort(self):
        if not self._closed:
            if self.archive:
                try:
                    self._zip.close()
                except OSError:
                    pass
                self.temporary_path.unlink(missing_ok=True)
            else:
                shutil.rmtree(self.temporary_path, ignore_errors=True)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if not self._closed:
            self.abort()
