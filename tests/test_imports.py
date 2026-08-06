def test_public_imports():
    import neutron_imaging_tools as nit

    from neutron_imaging_tools.filtering import remove_gammas, remove_outliers
    from neutron_imaging_tools.merging import combine_images, mad_adaptive_average
    from neutron_imaging_tools.normalization import normalize
    from neutron_imaging_tools.plotting import plot_image_comparison_row
    from neutron_imaging_tools.radiography import import_radiography_tiff_groups
    from neutron_imaging_tools.reconstruction import (
        TomographyData,
        crop2d_from_config,
        reconstruct_leap_chunk,
    )

    assert callable(remove_gammas)
    assert callable(remove_outliers)
    assert callable(combine_images)
    assert callable(mad_adaptive_average)
    assert callable(normalize)
    assert callable(plot_image_comparison_row)
    assert callable(import_radiography_tiff_groups)
    assert callable(TomographyData)
    assert callable(crop2d_from_config)
    assert callable(reconstruct_leap_chunk)

    assert callable(nit.filtering.remove_gammas)
    assert callable(nit.merging.combine_images)
    assert callable(nit.normalization.normalize)
    assert callable(nit.radiography.process_radiography_groups)
    assert callable(nit.reconstruction.filter_tomography_outliers)
    assert callable(nit.reconstruction.prepare_tomography_data)

    # Direct aliases remain available for existing notebooks but are not part
    # of the documented wildcard-import API.
    assert callable(nit.remove_gammas)
    assert callable(nit.combine_images)
