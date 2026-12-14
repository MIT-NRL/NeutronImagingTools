"""White alignment uses post-crop native coordinates and preserves dark counts."""
from unittest.mock import patch
import numpy as np
import pytest
import tifffile
from neutron_imaging_tools.workflow import default_recipe, validate_recipe, StageStore
from neutron_imaging_tools.workflow_runner import prepare_recipe, _read


def phantom(tmp_path, bins=(1, 1)):
    recipe = default_recipe()
    recipe['preparation']['reference_method'] = 'mean'
    recipe['loading'].update(crop=[4, 132, 6, 134], binning=list(bins))
    yy, xx = np.mgrid[:136, :140]
    white = 100 - 30 * np.exp(-((yy-64)**2 + (xx-66)**2)/40)
    projection = 100 - 30 * np.exp(-((yy-68)**2 + (xx-60)**2)/40)
    dark = 5 + yy * .001 + xx * .002
    for role, image in [('white', white), ('dark', dark), ('projection', projection)]:
        paths = []
        for i in range(3):
            path = tmp_path / f'{role}{i}.tif'
            tifffile.imwrite(path, image.astype('float32'))
            paths.append(str(path))
        recipe['input'][role+'_files'] = paths
    recipe['input']['angles_deg'] = [0, 60, 120]
    recipe['preparation']['white_alignment'] = dict(method='defect_minimum', points_yx=[[60, 60]], half=25, smooth_sigma=2.)
    return recipe


@pytest.mark.parametrize('bins', [(1, 1), (2, 4)])
@pytest.mark.parametrize('filtered', [False, True])
def test_alignment_phantom_and_resume(tmp_path, bins, filtered):
    recipe = phantom(tmp_path, bins)
    if filtered:
        recipe['preparation']['outliers'].update(enabled=True, dif=100., backend='scipy')
    run = tmp_path / 'run'
    summary = prepare_recipe(recipe, run_dir=run)
    result = summary['white_alignment']
    np.testing.assert_allclose(result['dy_dx_native'], [4, -6], atol=.25)
    store = StageStore(run / 'checkpoints')
    refs = store.open_stage('references')
    aligned = store.open_stage('references_aligned', parent='references_filtered' if filtered else 'references', verify_data=True)
    np.testing.assert_array_equal(refs['dark'][:], aligned['dark'][:])
    normalized = store.open_stage('normalized', parent='references_aligned')
    raw = _read(recipe['input']['projection_files'][0], recipe['loading']['crop'], bins)
    expected = (raw - aligned['dark'][:]) / (aligned['white'][:] - aligned['dark'][:])
    np.testing.assert_allclose(normalized['projections'][0], expected, rtol=1e-6)
    np.testing.assert_allclose(normalized['projections'][0], 1., atol=.01)
    with patch('neutron_imaging_tools.workflow_runner._read', side_effect=AssertionError('decoded resume')):
        prepare_recipe(recipe, run_dir=run)
    recipe['preparation']['white_alignment']['points_yx'] = [[61, 60]]
    with pytest.raises(ValueError, match='settings/source'):
        prepare_recipe(recipe, run_dir=run)


@pytest.mark.parametrize('config', [{}, {'points_yx': []}, {'points_yx': [[float('nan'), 1]]}, {'points_yx': [[1, 2]], 'projection_index': -1}])
def test_invalid_alignment_config(config):
    recipe = default_recipe()
    recipe['preparation']['white_alignment'] = config
    with pytest.raises(ValueError):
        validate_recipe(recipe)


def test_reference_alignment_consumes_cached_raw_projection(tmp_path):
    recipe = phantom(tmp_path)
    recipe['preparation']['outliers'].update(enabled=True, dif=20., backend='scipy')
    run = tmp_path / 'cached'
    prepare_recipe(recipe, run_dir=run, through='raw_filtered')
    store = StageStore(run / 'checkpoints')
    raw = store.open_stage('raw_filtered', verify_data=True)
    aligned = store.open_stage('references_aligned', parent='references_filtered', verify_data=True)
    info = aligned.attrs['metadata']['white_alignment_result']
    assert info['raw_filter_checkpoint'] == raw.attrs['identity']
    np.testing.assert_allclose(info['dy_dx_native'], [4, -6], atol=.25)
    assert not store.stage_path('normalized').exists()

    with patch('neutron_imaging_tools.workflow_runner._read', side_effect=AssertionError('decoded saved TIFF')):
        prepare_recipe(recipe, run_dir=run, through='normalized')
    normalized = store.open_stage('normalized', parent='references_aligned', verify_data=True)
    assert normalized.attrs['metadata']['raw_filter_checkpoint'] == raw.attrs['identity']
    expected = (raw['projections'][0] - aligned['dark'][:]) / (aligned['white'][:] - aligned['dark'][:])
    np.testing.assert_array_equal(normalized['projections'][0], expected)
