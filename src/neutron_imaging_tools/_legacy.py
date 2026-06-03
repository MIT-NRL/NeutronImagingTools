"""Backward-compatible imports for the pre-package-split API.

The implementation now lives in the focused modules beside this file.  This
module remains only so older notebooks or scripts that import from
``neutron_imaging_tools._legacy`` keep working during the transition.
"""

from .alignment import (
    FlatShiftMinSmoothedFromCoordinates,
    InteractiveFlatShiftMinSmoothed,
    shift_image,
)
from .dark_field import DarkFieldProcessor, FFTdirectoutput
from .filtering import remove_gammas, spotclean
from .io import (
    get_tiff_tags,
    import_tiff_stack,
    save_reconstructed_slices,
    save_tiff,
)
from .normalization import (
    correct_image,
    correct_image_hydrogen,
    correct_image_hydrogen2,
    dose_normalize_with_roi,
    minus_log,
    normalize,
    normalize_auto_background,
    normalize_dose,
    normalize_roi,
)
from .plotting import (
    plot_image,
    plot_image_comparison_row,
    plot_image_zoomed,
    plot_profiles,
)
from .radiography import import_radiography_tiff_groups, process_radiography_groups
from .reconstruction import bin_reconstruction_volume_3d
from .utils import (
    bin_2d_array,
    bin_2d_array_fast,
    epics_timestamp_to_local_datetime,
    find_center,
)

__all__ = [
    "normalize",
    "normalize_roi",
    "normalize_auto_background",
    "minus_log",
    "correct_image_hydrogen2",
    "correct_image_hydrogen",
    "normalize_dose",
    "correct_image",
    "dose_normalize_with_roi",
    "plot_image",
    "plot_image_comparison_row",
    "plot_profiles",
    "plot_image_zoomed",
    "find_center",
    "get_tiff_tags",
    "import_tiff_stack",
    "import_radiography_tiff_groups",
    "process_radiography_groups",
    "epics_timestamp_to_local_datetime",
    "save_reconstructed_slices",
    "bin_2d_array",
    "bin_2d_array_fast",
    "bin_reconstruction_volume_3d",
    "remove_gammas",
    "FFTdirectoutput",
    "DarkFieldProcessor",
    "spotclean",
    "save_tiff",
    "shift_image",
    "InteractiveFlatShiftMinSmoothed",
    "FlatShiftMinSmoothedFromCoordinates",
]
