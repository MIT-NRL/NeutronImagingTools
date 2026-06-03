def test_public_imports():
    from neutron_imaging_tools.filtering import remove_gammas
    from neutron_imaging_tools.normalization import normalize
    from neutron_imaging_tools.plotting import plot_image_comparison_row
    from neutron_imaging_tools.radiography import import_radiography_tiff_groups
    from neutron_imaging_tools.reconstruction import (
        TomographyData,
        crop2d_from_config,
        reconstruct_leap_chunk,
    )

    assert callable(remove_gammas)
    assert callable(normalize)
    assert callable(plot_image_comparison_row)
    assert callable(import_radiography_tiff_groups)
    assert callable(TomographyData)
    assert callable(crop2d_from_config)
    assert callable(reconstruct_leap_chunk)
