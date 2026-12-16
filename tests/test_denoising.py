import json
import numpy as np
import pytest
from neutron_imaging_tools.denoising import denoise_image, validate_denoising


@pytest.mark.parametrize('method', ['bm3d_cpu', 'bm3d_gpu', 'nlm', 'wavelet', 'tv', 'bilateral'])
def test_zero_measured_noise_preserves_nonconstant_image(method, monkeypatch):
    monkeypatch.setattr('neutron_imaging_tools.denoising.denoising_capabilities',
                        lambda: {method:{'available':True}})
    image = np.arange(256, dtype=np.float32).reshape(16,16) / 128 - .5
    np.testing.assert_array_equal(denoise_image(image, method, {'sigma':0}), image)


def test_explicit_smoothing_weight_is_honored_with_zero_noise():
    image = np.random.default_rng(32).uniform(0,1,(16,16)).astype(np.float32)
    result = denoise_image(image, 'tv', {'sigma':0,'weight':.1})
    assert not np.array_equal(result, image)
    assert np.isfinite(result).all()


def phantom():
    truth = np.full((48, 48), -0.2, dtype=np.float32)
    truth[12:36, 12:36] = 1.4
    return truth, truth + np.random.default_rng(12).normal(0, .08, truth.shape)


@pytest.mark.parametrize('method', ['nlm', 'wavelet', 'tv', 'bilateral'])
def test_denoisers_preserve_units_reduce_noise(method):
    truth, noisy = phantom()
    out, diag = denoise_image(noisy, method, {'sigma': .08}, return_diagnostics=True)
    assert out.dtype == np.float32 and out.shape == truth.shape
    assert np.mean((out-truth)**2) < np.mean((noisy-truth)**2)
    assert out[20:28, 20:28].mean() > 1.2
    assert out[:8].mean() < -.1
    json.dumps(diag)


def test_bm3d_cpu_phantom():
    pytest.importorskip('bm3dornl')
    truth, noisy = phantom()
    out, diag = denoise_image(noisy, 'bm3d_cpu', {'sigma': .08}, return_diagnostics=True)
    assert np.mean((out-truth)**2) < np.mean((noisy-truth)**2)
    assert out[20:28, 20:28].mean() > 1.2
    assert out[:8].mean() < -.1
    assert diag['sigma_backend_units'] == pytest.approx(.08 / (noisy.astype('f').max()-noisy.astype('f').min()))


def test_bm3d_job_gets_fresh_thread_budget_and_reuses_its_worker():
    pytest.importorskip("bm3dornl")
    psutil = pytest.importorskip("psutil")
    from neutron_imaging_tools._bm3d_worker import _CURRENT, run_bm3d
    from neutron_imaging_tools.resources import resource_context

    _, noisy = phantom()
    outputs, processes = [], []
    for cpus in (1, 4):
        with resource_context({"cpus": cpus}):
            outputs.append(denoise_image(noisy, "bm3d_cpu", {"sigma": .08}))
            process = _CURRENT.worker.process
            processes.append(process)
            assert psutil.Process(process.pid).environ()["RAYON_NUM_THREADS"] == str(cpus)
            assert psutil.Process(process.pid).num_threads() >= cpus + 1
            repeated = denoise_image(noisy, "bm3d_cpu", {"sigma": .08})
            if cpus == 4:
                striped = run_bm3d("bm3d", noisy.astype(np.float32), {"mode": "streak"})
                assert striped.shape == noisy.shape and np.isfinite(striped).all()
            assert _CURRENT.worker.process is process
            np.testing.assert_allclose(repeated, outputs[-1], atol=2e-5)
        assert process.poll() == 0
    assert processes[0].pid != processes[1].pid
    np.testing.assert_allclose(*outputs, atol=2e-4)


def test_cpu_sigma_affine_invariance():
    pytest.importorskip('bm3dornl')
    _, noisy = phantom()
    a = denoise_image(noisy, 'bm3d_cpu', {'sigma': .08})
    b = denoise_image(noisy * 4 - 3, 'bm3d_cpu', {'sigma': .32})
    np.testing.assert_allclose(b, a * 4 - 3, atol=2e-5)


@pytest.mark.parametrize('params', [{'typo': 1}, {'sigma': -1}, {'strength': 0}, {'patch_size': 4}, {'fast_mode': 'yes'}])
def test_validation(params):
    with pytest.raises(ValueError):
        validate_denoising('nlm', params)


def test_input_constant_and_memory():
    np.testing.assert_array_equal(denoise_image(np.full((8,8), 4), 'bm3d_gpu'), 4)
    with pytest.raises(ValueError):
        denoise_image([[np.nan]])
    with pytest.raises(ValueError):
        denoise_image(np.zeros((2,2,2)))
    with pytest.raises(MemoryError):
        denoise_image(np.ones((100,100)), 'nlm', memory_budget_mb=.001)


def test_missing_dependency(monkeypatch):
    import neutron_imaging_tools.denoising as d
    monkeypatch.setattr(d, '_installed', lambda name: False)
    with pytest.raises(ImportError, match='bm3d_cpu unavailable'):
        d.denoise_image(np.arange(64).reshape(8,8), 'bm3d_cpu')


def test_fake_gpu_sigma_and_units(monkeypatch):
    import sys
    import types
    import neutron_imaging_tools.denoising as d
    seen = {}
    def fake(image, sigma, chunk_size):
        seen.update(image=image, sigma=sigma, chunk_size=chunk_size)
        return image
    cp = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(
        memGetInfo=lambda: (8 * 1024**3, 8 * 1024**3))), ndarray=np.ndarray, asnumpy=np.asarray,
        get_default_memory_pool=lambda: types.SimpleNamespace(free_bytes=lambda: 0))
    monkeypatch.setitem(sys.modules, 'cupy', cp)
    monkeypatch.setitem(sys.modules, 'bm3d_cupy', types.SimpleNamespace(bm3d_gpu=fake))
    monkeypatch.setattr(d, '_installed', lambda name: True)
    a = np.arange(64, dtype=np.float32).reshape(8, 8) / 10 - 2
    out, diag = d.denoise_image(a, 'bm3d_gpu', {'sigma': .2, 'strength': 2, 'chunk_size': 16}, return_diagnostics=True, memory_budget_mb=.1)
    np.testing.assert_allclose(out, a, atol=1e-6)
    assert seen['sigma'] == pytest.approx(.4 / np.ptp(a))
    assert seen['image'].min() == 0 and seen['image'].max() == 1
    assert diag['device'] == 'cuda'


def test_gpu_rejects_noise_below_normalized_float32_resolution(monkeypatch):
    from neutron_imaging_tools import denoising

    monkeypatch.setattr(denoising, "_installed", lambda _: True)
    image = np.full((16, 16), .3, np.float32)
    image[0, 0] = -1e7
    with pytest.raises(ValueError, match="cannot resolve this noise sigma"):
        denoising.denoise_image(image, "bm3d_gpu", {"sigma": .02})


def test_strength_and_auto_canonicalization():
    assert validate_denoising('tv', {'sigma': 'auto'})['sigma'] is None
    _, noisy = phantom()
    a = denoise_image(noisy, 'tv', {'sigma': .04, 'strength': 2})
    b = denoise_image(noisy, 'tv', {'sigma': .08})
    np.testing.assert_array_equal(a, b)


def test_cpu_memory_models_streaming_candidates_and_workers(monkeypatch):
    from neutron_imaging_tools.denoising import _estimate_working_memory
    monkeypatch.setenv('RAYON_NUM_THREADS', '2')
    p = validate_denoising('bm3d_cpu')
    size = (4552, 4552)
    two = _estimate_working_memory(size, 'bm3d_cpu', p, {'cpus': 8})
    # Native 20 MP frames fit 20 GiB: candidates are streamed, not retained
    # for every reference. Search window affects time, not a dense matrix.
    assert two < 5 * 1024**3
    p['search_window'] = 96
    assert _estimate_working_memory(size, 'bm3d_cpu', p, {'cpus': 8}) == two
    monkeypatch.setenv('RAYON_NUM_THREADS', '4')
    assert _estimate_working_memory(size, 'bm3d_cpu', p, {'cpus': 8}) > two
    monkeypatch.setenv('BM3D_TRANSFORM_CACHE_CAPACITY', '8192')
    assert _estimate_working_memory(size, 'bm3d_cpu', p, {'cpus': 8}) > two


def test_macos_bm3d_reclaim_requires_local_explicit_budget(monkeypatch):
    from neutron_imaging_tools import denoising as d, resources

    limits = dict(cpus=10, memory_bytes=1024**2, allocation_bytes=16 * 1024**3)
    monkeypatch.setattr(resources, 'detect_local_limits', lambda: limits)
    monkeypatch.setattr(d.sys, 'platform', 'darwin')
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    assert d.macos_bm3d_budget_mb(16 * 1024, limits) == .8 * 16 * 1024
    assert d.macos_bm3d_budget_mb(None, limits) is None
    image = np.ones((64, 64), np.float32)
    with pytest.raises(MemoryError):
        denoise_image(image, 'bm3d_cpu', memory_budget_mb=128)
    kwargs = dict(allow_macos_reclaim=True, memory_budget_mb=128)
    _, diag = denoise_image(image, 'bm3d_cpu', return_diagnostics=True, **kwargs)
    assert diag['memory_budget_mb'] == 128
    with pytest.raises(MemoryError):
        denoise_image(image, 'bm3d_cpu', allow_macos_reclaim=True, memory_budget_mb=.1)
    assert d.macos_bm3d_budget_mb(128, dict(limits, allocation_constrained=True)) is None
    monkeypatch.setenv('SLURM_JOB_ID', 'test')
    with pytest.raises(MemoryError):
        denoise_image(image, 'bm3d_cpu', **kwargs)
    monkeypatch.delenv('SLURM_JOB_ID')
    monkeypatch.setattr(d.sys, 'platform', 'linux')
    with pytest.raises(MemoryError):
        denoise_image(image, 'bm3d_cpu', **kwargs)


def test_planned_denoising_keeps_worker_share_and_emergency_guard(monkeypatch):
    from neutron_imaging_tools import resources
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    limits = dict(cpus=2, memory_bytes=2 * 1024**3, allocation_bytes=16 * 1024**3)
    monkeypatch.setattr(resources, "detect_local_limits", lambda: limits)
    image = np.ones((32, 32), np.float32)
    kwargs = dict(planned_headroom=True, return_diagnostics=True, memory_budget_mb=3072)
    _, diag = denoise_image(image, "bm3d_cpu", **kwargs)
    assert diag["memory_budget_mb"] == 3072
    limits["memory_bytes"] = 1024**2
    with pytest.raises(MemoryError):
        denoise_image(image, "bm3d_cpu", **kwargs)
