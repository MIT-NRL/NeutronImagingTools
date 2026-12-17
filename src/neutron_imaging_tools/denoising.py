"""Frame-local radiograph denoising; all intensity parameters use input units.

BM3D CPU uses ORNL generic two-pass BM3D, never its streak correction.
Automatic sigma uses a bounded, decimated wavelet estimate; correlated noise
and decimation can bias it. Explicit measured sigma is preferable.
"""
from __future__ import annotations

import importlib.util
from importlib.metadata import version, PackageNotFoundError
import math
import os
import sys
import time
import numpy as np

_DEFAULTS = {
    'none': {},
    'bm3d_cpu': dict(sigma=None, patch_size=8, step_size=4, search_window=24,
                     max_matches=16, threshold=2.7, search_step=1),
    'bm3d_gpu': dict(sigma=None, chunk_size=2048),
    'nlm': dict(sigma=None, h=None, patch_size=7, patch_distance=11, fast_mode=True),
    'wavelet': dict(sigma=None, wavelet='db2', wavelet_levels=None),
    'tv': dict(sigma=None, weight=None, eps=0.0002, max_num_iter=200),
    'bilateral': dict(sigma=None, sigma_color=None, sigma_spatial=1.0, win_size=None, bins=10000),
}

for _method, _defaults in _DEFAULTS.items():
    if _method != 'none':
        _defaults['strength'] = 1.0


def _installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ImportError):
        return False


def denoising_capabilities():
    """Cheap dependency probes only: GPU runtime/VRAM is checked on execution."""
    result = {}
    for method in _DEFAULTS:
        dep = ('bm3dornl' if method == 'bm3d_cpu' else 'bm3d_cupy'
               if method == 'bm3d_gpu' else 'skimage' if method != 'none' else None)
        available = dep is None or _installed(dep)
        if method == 'bm3d_gpu':
            available = available and _installed('cupy')
        reason = None if available else f"Install optional dependency {dep}" + (' and CuPy matching your CUDA runtime' if method == 'bm3d_gpu' else '')
        result[method] = dict(available=available, dependency_reason=reason,
                              reason=reason, device='cuda' if method == 'bm3d_gpu' else 'cpu',
                              runtime_checked=False)
    return result


def gpu_denoising_status():
    """Check local CUDA availability only for callers that request a runtime probe."""
    status = denoising_capabilities()["bm3d_gpu"]
    if status["available"]:
        try:
            import cupy

            if cupy.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("no CUDA GPU is visible")
        except (ImportError, OSError, RuntimeError) as exc:
            status.update(available=False, reason=f"GPU BM3D requires a visible CUDA GPU: {exc}")
        status["runtime_checked"] = True
    return status


def _number(value, key, *, positive=True, integer=False, odd=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f'{key} must be a number')
    if not math.isfinite(float(value)) or (value <= 0 if positive else value < 0):
        raise ValueError(f'{key} must be finite and {"positive" if positive else "nonnegative"}')
    if integer and (int(value) != value or (odd and int(value) % 2 != 1)):
        raise ValueError(f'{key} must be a {"positive odd " if odd else "positive "}integer')


def _parameters(method, params):
    if method not in _DEFAULTS:
        raise ValueError(f'Unknown denoising method {method!r}; choose from {list(_DEFAULTS)}')
    p = dict(_DEFAULTS[method])
    supplied = dict(params or {})
    unknown = set(supplied) - set(p)
    if unknown:
        raise ValueError(f'Unsupported {method} parameters: {sorted(unknown)}')
    p.update(supplied)
    if p.get('sigma') == 'auto':
        p['sigma'] = None
    integers = {'patch_size', 'patch_distance', 'step_size', 'search_window', 'search_step',
                'max_matches', 'max_num_iter', 'chunk_size', 'bins', 'wavelet_levels', 'win_size'}
    for key, value in p.items():
        if value is None:
            if key not in {'sigma', 'h', 'wavelet_levels', 'sigma_color', 'win_size', 'weight'}:
                raise ValueError(f'{key} cannot be None')
            continue
        if key == 'fast_mode':
            if not isinstance(value, bool):
                raise ValueError('fast_mode must be boolean')
        elif key == 'wavelet':
            if not isinstance(value, str) or not value:
                raise ValueError('wavelet must be a nonempty wavelet name')
        else:
            _number(value, key, positive=key != 'sigma', integer=key in integers,
                    odd=key == 'win_size' or (key == 'patch_size' and method == 'nlm'))
            p[key] = int(value) if key in integers else float(value)
    if method == 'bm3d_cpu':
        if p['patch_size'] not in (4, 8, 16):
            raise ValueError('BM3D patch_size must be 4, 8, or 16')
        if p['step_size'] > p['patch_size']:
            raise ValueError('step_size must not exceed patch_size')
        if p['search_window'] < p['patch_size']:
            raise ValueError('search_window must be at least patch_size')
    return p


def validate_denoising(method='none', params=None):
    """Validate/canonicalize parameters without importing backends or CUDA."""
    return _parameters(method, params)


def _cancel(event):
    if event is not None and event.is_set():
        raise InterruptedError('Denoising cancelled')


def _estimate_working_memory(shape, method, params, limits):
    pixels = math.prod(shape)
    estimate = pixels * (160 if method.startswith('bm3d') else 96 if method == 'nlm' else 64)
    if method == 'bm3d_cpu':
        # Verified against bm3dornl v0.12.1 commit 9c5193ff503b805ee087e837e6ab7ef7e50d1c7b:
        # block_matching.rs find_similar_patches_into retains only max_matches,
        # streaming candidate comparisons (no refs*candidates distance matrix).
        # pipeline.rs 734-768/1549-1566 has one reusable scratch/cache per Rayon
        # chunk and tiled sum/weight accumulators. Bound each worker's tiles by
        # a full image pair even though coordinate chunks usually touch fewer.
        # https://github.com/ornlneutronimaging/bm3dornl/blob/v0.12.1/src/rust_core/crates/bm3d_core/src/pipeline.rs
        def env_int(key, default):
            try:
                value = int(os.environ.get(key, default))
                return value if value >= 0 else default
            except (ValueError, TypeError):
                return default
        workers = max(1, env_int('RAYON_NUM_THREADS', limits['cpus']) or limits['cpus'])
        refs = math.ceil(shape[0] / params['step_size']) * math.ceil(shape[1] / params['step_size'])
        workers = min(workers, refs)
        cache = env_int('BM3D_TRANSFORM_CACHE_CAPACITY', 512)
        area = params['patch_size'] ** 2
        # Two complex caches + keys, transform/group scratch, allocation margin.
        worker_scratch = cache * (area * 16 + 32) + params['max_matches'] * area * 128 + 1024**2
        estimate += workers * (pixels * 8 + worker_scratch)
    return estimate


def macos_bm3d_budget_mb(request_mb, limits):
    """Local radiography can use reclaimable memory up to the process budget.

    Keep 20% of physical RAM outside the estimate. Never count swap as RAM
    or relax an allocation imposed by a scheduler.
    """
    if (request_mb is None or sys.platform != "darwin" or limits.get("allocation_constrained")
            or os.environ.get("SLURM_JOB_ID") or not limits.get("allocation_bytes")):
        return None
    return min(request_mb, 0.8 * limits["allocation_bytes"] / 1024**2)


def denoise_image(image, method='none', params=None, *, return_diagnostics=False,
                  cancel_event=None, memory_budget_mb=None, allow_macos_reclaim=False,
                  planned_headroom=False):
    """Denoise one finite 2D frame, preserving input intensity units.

    Returns float32, or (float32 image, JSON-serializable diagnostics). Cancellation
    is checked before/after native calls; running native kernels cannot be stopped.
    memory_budget_mb limits the estimate, not actual allocations.
    planned_headroom means a planner already deducted application usage.
    allow_macos_reclaim opts local CPU BM3D into a physical RAM ceiling
    instead of the instantaneous availability check. Requires an explicit budget.
    """
    started = time.perf_counter()
    p = _parameters(method, params)
    a = np.asarray(image)
    if a.ndim != 2 or not a.size or not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a):
        raise ValueError('image must be a nonempty real 2D array')
    if not np.isfinite(a).all():
        raise ValueError('image must contain only finite values')
    _cancel(cancel_event)
    if memory_budget_mb is not None:
        _number(memory_budget_mb, 'memory_budget_mb')
    from .resources import detect_local_limits
    limits = detect_local_limits()
    available_mb = limits['memory_bytes'] * 0.8 / 1024**2
    local_budget = (macos_bm3d_budget_mb(memory_budget_mb, limits)
                    if method == "bm3d_cpu" and allow_macos_reclaim else None)
    if planned_headroom and memory_budget_mb is not None:
        from .preparation_memory import application_headroom

        # Do not charge the process a second time against a per-worker share.
        memory_budget_mb = application_headroom(memory_budget_mb * 1024**2, limits, resident=0) / 1024**2
    elif local_budget is not None:
        memory_budget_mb = local_budget
    elif memory_budget_mb is None:
        memory_budget_mb = available_mb
    else:
        memory_budget_mb = min(memory_budget_mb, available_mb)
    estimated_bytes = _estimate_working_memory(a.shape, method, p, limits)
    if method == 'bm3d_cpu':
        from ._bm3d_worker import worker_overhead_bytes

        estimated_bytes += worker_overhead_bytes(a.size * np.dtype(np.float32).itemsize)
    if memory_budget_mb is not None and estimated_bytes > memory_budget_mb * 1024**2:
        raise MemoryError(f'{method} estimated working memory {estimated_bytes / 1024**2:.0f} MiB exceeds budget {memory_budget_mb} MiB; use a smaller image or larger budget')
    a = np.array(a, dtype=np.float32, order='C', copy=True)
    if not np.isfinite(a).all():
        raise ValueError('image values exceed finite float32 range')
    lo, hi = float(a.min()), float(a.max())
    diag = dict(method=method, device='cuda' if method == 'bm3d_gpu' else 'cpu',
                effective_params=p.copy(), sigma_input_units=None, sigma_estimation=None,
                package_versions={'numpy': np.__version__}, estimated_memory_mb=estimated_bytes / 1024**2,
                input_range=[lo, hi], cancellation='before_and_after_native_call')
    if planned_headroom or local_budget is not None:
        diag.update(memory_budget_mb=memory_budget_mb, available_at_start_mb=limits["memory_bytes"] / 1024**2)
    if method == 'bm3d_cpu' and min(a.shape) < p['patch_size']:
        raise ValueError('BM3D image dimensions must be at least patch_size')
    if method == 'none' or hi == lo:
        out = a.copy()
        diag['constant_image'] = hi == lo
    else:
        cap = denoising_capabilities()[method]
        if not cap['available']:
            raise ImportError(f'{method} unavailable: {cap["dependency_reason"]}')
        dep = 'bm3dornl' if method == 'bm3d_cpu' else 'bm3d-cupy' if method == 'bm3d_gpu' else 'scikit-image'
        try:
            diag['package_versions'][dep] = version(dep)
        except PackageNotFoundError:
            diag['package_versions'][dep] = 'unknown'
        if 'sigma' in p:
            if p['sigma'] is None:
                from skimage.restoration import estimate_sigma
                stride = max(1, math.ceil(max(a.shape) / 512))
                sigma = float(estimate_sigma(a[::stride, ::stride], channel_axis=None, average_sigmas=True))
                diag['sigma_estimation'] = dict(method='wavelet_MAD', stride=stride,
                    note='Decimation/correlated noise can bias this bounded-work estimate')
            else:
                sigma = float(p['sigma'])
            p['sigma'] = sigma * p['strength']
            diag['sigma_effective_input_units'] = p['sigma']
            diag['sigma_input_units'] = sigma
        if p.get('sigma') == 0 and not any(p.get(k) is not None for k in ('weight', 'sigma_color', 'h')):
            out = a.copy()
        elif method == 'bm3d_cpu':
            from ._bm3d_worker import run_bm3d
            kwargs = {k: v for k, v in p.items() if k not in {'sigma', 'strength'}}
            diag['sigma_backend_units'] = p['sigma'] / (hi - lo)
            out = a.copy() if p['sigma'] == 0 else run_bm3d(
                'denoise', a, dict(mode='generic', sigma_random=diag['sigma_backend_units'], **kwargs))
            diag['implementation'] = 'bm3dornl generic 2D Rust (internal minmax normalization)'
        elif method == 'bm3d_gpu':
            out = _gpu(a, p, diag)
        else:
            from skimage import restoration as r
            kwargs = {k: v for k, v in p.items() if k != 'strength'}
            if method == 'nlm':
                p['h'] = 0.8 * p['sigma'] if p['h'] is None else p['h']
                kwargs['h'] = p['h']
                out = r.denoise_nl_means(a, **kwargs, preserve_range=True, channel_axis=None)
            elif method == 'wavelet':
                out = r.denoise_wavelet(a, **kwargs, method='BayesShrink', mode='soft',
                                       rescale_sigma=False, channel_axis=None)
            elif method == 'tv':
                p['weight'] = p['sigma'] if p['weight'] is None else p['weight']
                kwargs.pop('sigma')
                kwargs['weight'] = p['weight']
                out = r.denoise_tv_chambolle(a, **kwargs, channel_axis=None)
            else:
                kwargs.pop('sigma')
                p['sigma_color'] = p['sigma'] if p['sigma_color'] is None else p['sigma_color']
                kwargs['sigma_color'] = p['sigma_color']
                out = r.denoise_bilateral(a, **kwargs, channel_axis=None)
    _cancel(cancel_event)
    out = np.asarray(out, dtype=np.float32)
    if out.shape != a.shape or not np.isfinite(out).all():
        raise RuntimeError(f'{method} returned invalid shape or nonfinite values')
    diag['effective_params'] = p
    diag['elapsed_seconds'] = time.perf_counter() - started
    return (out, diag) if return_diagnostics else out


def _gpu(a, p, diag):
    low, high = diag["input_range"]
    span = high - low
    sigma = p["sigma"] / span
    if sigma < np.finfo(np.float32).eps:
        raise ValueError(
            "GPU BM3D cannot resolve this noise sigma over the selected projection's "
            f"transmission range ({low:.4g} to {high:.4g}). "
            "Inspect extreme transmission pixels and correct them before denoising."
        )
    import cupy as cp
    from bm3d_cupy import bm3d_gpu
    try:
        free, total = cp.cuda.runtime.memGetInfo()
        free = min(total, free + cp.get_default_memory_pool().free_bytes())
    except Exception as exc:
        raise RuntimeError(f'BM3D GPU CUDA runtime unavailable: {exc}') from exc
    # A chunk has reference groups, candidate matching, transforms and temporary buffers.
    needed = a.size * 1024 + p['chunk_size'] * (39 * 39 * 64 * 16 + 32 * 64 * 64)
    diag['estimated_gpu_memory_mb'] = needed / 1024**2
    diag['gpu_free_memory_mb'] = free / 1024**2
    if needed > free * 0.8:
        raise MemoryError('BM3D GPU estimated working memory exceeds available VRAM; reduce chunk_size or image size')
    normalized = (a - low) / span
    diag['sigma_backend_units'] = sigma
    diag['implementation'] = 'bm3d_cupy CUDA (affine normalized input); distinct from ORNL CPU'
    result = bm3d_gpu(normalized, sigma=sigma, chunk_size=p['chunk_size'])
    if isinstance(result, cp.ndarray):
        result = cp.asnumpy(result)
    return np.asarray(result) * span + low
