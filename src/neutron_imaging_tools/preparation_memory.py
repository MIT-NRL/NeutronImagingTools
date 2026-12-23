"""Working-memory estimates for tomography preparation stages."""

from math import prod
import os


GIB = 1024**3
MIB = 1024**2
REFERENCE_ROWS = 32
NORMALIZATION_ROWS = 64
# A two-element Python list, its integer coordinates and one parent-list slot.
REPAIR_POSITION_BYTES = 136


def preparation_working_bytes(
    stage, detector_shape, *, source_shape=None, reference_count=1,
    reference_halo=6, reference_stride=8, reference_calibration=False,
    dose_roi=None, denoise_method="none", angle_count=1, stripe_method="sorting",
    stripe_rows=1,
):
    """Estimate additional bytes for one active preparation step.

    Supply the native detector shape for operations that read source TIFFs.
    Leave it unset for operations reading checkpoint arrays exclusively.
    """
    height, width = detector_shape
    pixels = height * width
    # One native decode and its temporary contiguous/binning input. TIFFs
    # directly mapped from disk and streamed rows usually need much less.
    native = 8 * prod(source_shape) if source_shape is not None else 0
    # Space for codec buffers, metadata, and library setup on first use.
    overhead = 16 * MIB
    if stage == "references":
        tile = min(height, REFERENCE_ROWS + 2 * reference_halo) * width
        # Input stack, temporal median/MAD workspaces, masks and local weights.
        merge = tile * (28 * reference_count + 104)
        calibration = 0
        if reference_calibration:
            samples = ((height + reference_stride - 1) // reference_stride
                       * ((width + reference_stride - 1) // reference_stride))
            calibration = samples * 48
        return overhead + native + merge + calibration
    if stage in ("raw_filter", "reference_filter", "transmission_filter"):
        # Source, working and output arrays, residual, median, masks, and
        # threshold calibration samples. No reference planes are held here.
        return overhead + max(native + 8 * pixels, 30 * pixels + 40 * MIB)
    if stage == "white_alignment":
        return overhead + max(native + 8 * pixels, 44 * pixels)
    if stage in ("flat_corrected", "normalized", "dose_checkpoint"):
        roi_pixels = 0
        if dose_roi is not None:
            y0, y1, x0, x1 = dose_roi
            roi_pixels = (y1 - y0) * (x1 - x0)
        if stage == "dose_checkpoint":
            return overhead + max(5 * pixels, 4 * (pixels + roi_pixels))
        tile = min(height, NORMALIZATION_ROWS + 4) * width
        # One source and one transmission projection, row-band arithmetic
        # and repair workspace, and a copy of the ROI for the exact median.
        return overhead + max(native + 4 * pixels, 8 * pixels + 128 * tile + 4 * roi_pixels)
    if stage == "striped":
        # Row-block copies and diagnostics coexist with one sinogram's
        # scratch arrays. Dense Fourier decomposition needs square matrices.
        sinogram = angle_count * width
        if stripe_method == "vo_gpu":
            # Host row block, contiguous transfer staging and returned batch.
            return overhead + 20 * stripe_rows * sinogram
        scratch = (128 if stripe_method == "bm3d" else 96) * sinogram
        if stripe_method == "fourier_svd":
            scratch += 32 * min(angle_count, width)**2
        return overhead + scratch + 32 * stripe_rows * sinogram
    if stage == "preprocessed":
        bytes_per_pixel = {"none": 8, "median": 40, "bilateral": 48,
                           "nlm": 80, "bm3d_cpu": 64, "bm3d_gpu": 160}[denoise_method]
        return overhead + bytes_per_pixel * pixels
    if stage == "attenuation":
        return overhead + 16 * pixels
    raise ValueError(f"Unknown preparation memory stage: {stage}")


def process_resident_bytes():
    """Return the current process's resident memory."""
    try:
        import psutil

        return psutil.Process().memory_info().rss
    except (ImportError, OSError):
        try:
            with open("/proc/self/statm", encoding="utf-8") as stats:
                return int(stats.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            return 256 * MIB


def preparation_available_bytes(budget_gb):
    """New stage allocations share the remaining application budget."""
    return application_headroom(budget_gb * GIB)


def check_preparation_memory(estimated_bytes, budget_gb, operation):
    available = preparation_available_bytes(budget_gb)
    if estimated_bytes > available:
        raise MemoryError(
            f"Preparation needs about {estimated_bytes / GIB:.2f} GiB of additional "
            f"working memory for {operation}. About {available / GIB:.2f} GiB is "
            f"available under the effective budget of {budget_gb} GiB. "
            "Increase the allocation or use stronger binning/cropping."
        )
    return available


def application_resident_bytes():
    """Charge the GUI RSS once and workers' private pages where available."""
    total = process_resident_bytes()
    try:
        import psutil
    except ImportError:
        return total
    try:
        root = psutil.Process()
        launcher = os.environ.get("NIT_LOCAL_LAUNCHER_PID", "")
        if launcher.isdecimal():
            # A detached job can survive its GUI. Only trust a live ancestor.
            for ancestor in root.parents():
                if ancestor.pid == int(launcher):
                    root = ancestor
                    total = root.memory_info().rss
                    break
        children = root.children(recursive=True)
    except (psutil.Error, OSError):
        return total
    for child in children:
        try:
            total += child.memory_full_info().uss
        except (AttributeError, psutil.Error, OSError):
            try:
                total += child.memory_info().rss
            except (psutil.Error, OSError):
                pass  # A short-lived worker may already have exited.
    return total


def application_headroom(budget_bytes, limits=None, resident=None):
    """Estimate additional bytes, preserving allocation and pressure guards."""
    from .resources import detect_local_limits

    if limits is None:
        limits = detect_local_limits()
    if resident is None:
        resident = application_resident_bytes()
    available = limits["memory_bytes"]
    allocation = limits.get("allocation_bytes")
    requested = max(0, int(budget_bytes))
    if not allocation or limits.get("allocation_constrained") or os.environ.get("SLURM_JOB_ID"):
        # The independent cgroup headroom already excludes resident usage.
        return max(0, min(available, min(requested, allocation or requested) - resident))
    # Reserve a small OS margin even when a user requests all physical RAM.
    # Under severe pressure restrict new work to half the remaining RAM.
    reserve = min(GIB, allocation // 10)
    remaining = max(0, min(requested, allocation - reserve) - resident)
    if available < reserve:
        return min(remaining, available // 2)
    return remaining


def shared_leap_bytes(method, volume_bytes, projection_bytes, *, regularized=False):
    """Estimate a shared CPU-resident solve, including arithmetic temporaries.

    LEAP 1.26, one subset. RWLS retains the iterate, gradients, direction,
    preconditioner and preconditioned gradient. SIRT and MLTR need fewer
    simultaneous volumes. Include extra work arrays for TV gradients.
    """
    method = method.upper()
    volumes, projections = {
        "SIRT": (5, 5), "MLTR": (6, 6), "ASDPOCS": (8, 6),
        "RWLS": (8, 6), "RWLS + TV": (8, 6),
    }[method]
    if method == "RWLS + TV" or (regularized and method in ("RWLS", "MLTR")):
        volumes += 2
    return volumes * volume_bytes + projections * projection_bytes
