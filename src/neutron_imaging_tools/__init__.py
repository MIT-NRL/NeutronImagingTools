"""Neutron imaging utilities."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("neutron-imaging-tools")
except PackageNotFoundError:
    __version__ = "unknown"

from . import (
    alignment,
    dark_field,
    filtering,
    io,
    merging,
    normalization,
    plotting,
    radiography,
    reconstruction,
    utils,
)

# Backward-compatible direct aliases for existing notebooks. New code should
# prefer module-qualified calls such as ``nit.filtering.remove_gammas``.
from .normalization import normalize, normalize_roi, normalize_auto_background, minus_log
from .filtering import (
    estimate_outlier_threshold,
    remove_gammas,
    remove_outliers,
    spotclean,
)
from .merging import MERGE_METHODS, combine_images, mad_adaptive_average, mad_average
from .plotting import plot_image, plot_image_comparison_row
from .radiography import import_radiography_tiff_groups, process_radiography_groups

__all__ = [
    "__version__",
    "alignment",
    "dark_field",
    "filtering",
    "io",
    "merging",
    "normalization",
    "plotting",
    "radiography",
    "reconstruction",
    "utils",
]
