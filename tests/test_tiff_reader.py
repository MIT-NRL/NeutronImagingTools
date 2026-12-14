"""Shared detector TIFF loading behavior and allocation boundaries."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from neutron_imaging_tools.io import read_tiff_image, import_tiff_stack
from neutron_imaging_tools import utils


def test_crop_bin_native_and_fractional(tmp_path):
    data = np.arange(63, dtype=np.uint16).reshape(7, 9)
    path = tmp_path / 'raw.tif'
    tifffile.imwrite(path, data)
    original = utils.bin_2d_array_fast
    seen = []
    def observe(arr, *args, **kwargs):
        seen.append((arr.dtype, np.shares_memory(arr, arr.base)))
        return original(arr, *args, **kwargs)
    with patch('neutron_imaging_tools.io.bin_2d_array_fast', side_effect=observe):
        result = read_tiff_image(path, crop_region=(slice(1, 7), slice(1, 8)), binning=(2, 2))
    expected = data[1:7, 1:7].reshape(3, 2, 3, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(result, expected)
    assert result.dtype == np.float32 and result.flags.c_contiguous
    assert seen[0][0] == np.uint16
    np.testing.assert_array_equal(tifffile.imread(path), data)
    raw = read_tiff_image(path, dtype=None)
    assert raw.dtype == data.dtype
    np.testing.assert_array_equal(raw, data)


def test_compressed_decode_limit_precedes_allocation(tmp_path):
    data = np.arange(35, dtype=np.uint16).reshape(5, 7)
    path = tmp_path / 'compressed.tif'
    tifffile.imwrite(path, data, compression='deflate')
    with patch.object(tifffile.TiffPageSeries, 'asarray', side_effect=AssertionError('decoded')):
        with pytest.raises(MemoryError, match='70 bytes'):
            read_tiff_image(path, max_decode_bytes=69, crop_region=(slice(1), slice(1)))
    np.testing.assert_array_equal(read_tiff_image(path, max_decode_bytes=70), data)


@pytest.mark.parametrize('shape', [(1, 7), (7, 1), (1, 1), (1, 1, 7)])
def test_preserves_singleton_detector_axes(tmp_path, shape):
    data = np.ones(shape, dtype=np.uint16)
    path = tmp_path / 'single.tif'
    tifffile.imwrite(path, data, photometric='minisblack', metadata={'axes': 'QYX' if len(shape) == 3 else 'YX'})
    assert read_tiff_image(path).shape == shape[-2:]


def test_reject_stack_and_accept_explicit_rgb(tmp_path):
    path = tmp_path / 'stack.tif'
    tifffile.imwrite(path, np.zeros((2, 5, 7), dtype=np.uint16), photometric='minisblack')
    with pytest.raises(ValueError, match='2D TIFF'):
        read_tiff_image(path)
    rgb = np.arange(5 * 7 * 4, dtype=np.uint16).reshape(5, 7, 4)
    tifffile.imwrite(path, rgb, photometric='rgb')
    with pytest.raises(ValueError, match='2D TIFF'):
        read_tiff_image(path)
    np.testing.assert_array_equal(read_tiff_image(path, allow_rgb=True), np.median(rgb[..., :3], axis=-1))


def test_importer_default_dtype_and_sort(tmp_path):
    for name, offset in [('b', 2), ('a', 0)]:
        tifffile.imwrite(tmp_path / f'{name}.tif', np.arange(16, dtype=np.uint16).reshape(4, 4) + offset)
    result, metadata = import_tiff_stack(tmp_path, binning=(2, 2), include_tags=False, metadata_fields={}, show_progress=False)
    assert result.dtype == np.uint16
    assert [p.name for p in metadata['files']] == ['a.tif', 'b.tif']
    assert result[0, 0, 0] == 2


def test_numba_thread_mask_is_set_in_each_worker():
    if utils._NUMBA_MODULE is None:
        pytest.skip('Numba unavailable')
    def worker(_):
        utils._NUMBA_MODULE.set_num_threads(2)
        utils._set_numba_threads_if_needed(1)
        return utils._NUMBA_MODULE.get_num_threads()
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(worker, range(4))) == [1] * 4


def test_concurrent_binning_matches_parallel_kernel():
    data = np.random.default_rng(27).uniform(0, 65535, (513, 1026)).astype(np.float32)
    expected = utils.bin_2d_array_fast(data, (3, 2), ncore=2)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(
            lambda _: utils.bin_2d_array_fast(data, (3, 2), ncore=1), range(8)
        ):
            np.testing.assert_array_equal(result, expected)


def test_requested_numba_threads_respect_compiled_pool():
    numba = utils._NUMBA_MODULE
    if numba is None:
        pytest.skip('Numba unavailable')
    previous = numba.get_num_threads()
    try:
        utils._set_numba_threads_if_needed(numba.config.NUMBA_NUM_THREADS + 1)
        assert numba.get_num_threads() == numba.config.NUMBA_NUM_THREADS
    finally:
        numba.set_num_threads(previous)


def test_minimum_detector_shape_precedes_mapping_and_decode(tmp_path):
    path = tmp_path / 'small.tif'
    tifffile.imwrite(path, np.ones((5, 7), dtype=np.uint16), compression='deflate')
    with patch('neutron_imaging_tools.io.tifffile.memmap', side_effect=AssertionError('mapped')):
        with patch.object(tifffile.TiffPageSeries, 'asarray', side_effect=AssertionError('decoded')):
            with pytest.raises(ValueError, match='minimum_shape'):
                read_tiff_image(path, minimum_shape=(6, 7))
    assert read_tiff_image(path, minimum_shape=(5, 7)).shape == (5, 7)


@pytest.mark.parametrize('planar', ['contig', 'separate'])
def test_minimum_rgb_detector_shape(tmp_path, planar):
    shape = (5, 7, 3) if planar == 'contig' else (3, 5, 7)
    path = tmp_path / 'rgb.tif'
    tifffile.imwrite(path, np.ones(shape, dtype=np.uint16), photometric='rgb', planarconfig=planar)
    assert read_tiff_image(path, allow_rgb=True, minimum_shape=(5, 7)).shape == (5, 7)
    with pytest.raises(ValueError, match='minimum_shape'):
        read_tiff_image(path, allow_rgb=True, minimum_shape=(5, 8))
