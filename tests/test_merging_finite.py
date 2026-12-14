"""Finite-observation behavior of robust temporal merging."""
import warnings

import numpy as np
import pytest

from neutron_imaging_tools.merging import combine_images


@pytest.mark.parametrize('method',['mad','mad_adaptive'])
def test_invalid_observation_does_not_contaminate_neighboring_pixels(method):
    source=np.full((4,17,19),200.,np.float32)
    source[0,8,9]=np.nan
    source[1,8,9]=np.inf
    original=source.copy()
    result,diagnostics=combine_images(source,method=method,return_diagnostics=True)
    np.testing.assert_array_equal(result,np.full((17,19),200.,np.float32))
    assert diagnostics['accepted_count'][8,9]==2
    assert diagnostics['accepted_count'][0,0]==4
    np.testing.assert_array_equal(source,original)


@pytest.mark.parametrize('method',['mad','mad_adaptive'])
def test_all_missing_pixel_stays_invalid_without_spreading(method):
    source=np.full((3,13,15),70.,np.float32)
    source[:,6,7]=[np.nan,np.inf,-np.inf]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result,diagnostics=combine_images(source,method=method,return_diagnostics=True)
    assert not caught
    invalid=~np.isfinite(result)
    assert invalid.sum()==1 and invalid[6,7]
    assert diagnostics['accepted_count'][6,7]==0
    np.testing.assert_array_equal(result[~invalid],np.full(13*15-1,70.,np.float32))


@pytest.mark.parametrize('shape',[(1,7),(7,1),(1,1)])
@pytest.mark.parametrize('method',['mad','mad_adaptive'])
def test_singleton_detector_dimensions_remain_two_dimensional(shape,method):
    result=combine_images(np.full((3,*shape),12.,np.float32),method=method)
    assert result.shape==shape
    np.testing.assert_array_equal(result,np.full(shape,12.,np.float32))


@pytest.mark.parametrize('method',['mad','mad_adaptive'])
def test_single_frame_diagnostics_count_finite_observations(method):
    source=np.array([[2.,np.nan]],np.float32)
    result,diagnostics=combine_images(source,method=method,return_diagnostics=True)
    np.testing.assert_array_equal(result,source)
    np.testing.assert_array_equal(diagnostics['accepted_count'],[[1,0]])


def test_empty_detector_arrays_are_rejected():
    with pytest.raises(ValueError,match='nonempty'):
        combine_images(np.empty((0,4,5)),method='mad_adaptive')
