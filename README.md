# NeutronImagingTools

Python utilities for neutron imaging workflows, including radiography import, normalization, plotting, gamma/zinger filtering, alignment, dark-field processing, and future reconstruction tools.

## Package layout

```text
src/neutron_imaging_tools/
├── normalization.py    # transmission, ROI, dose, and background normalization
├── plotting.py         # image/profile plotting helpers
├── filtering.py        # gamma/zinger and spot-cleaning tools
├── io.py               # TIFF loading/saving and tag helpers
├── radiography.py      # grouped radiography import and processing
├── reconstruction.py   # reconstruction-oriented helpers and future tools
├── alignment.py        # image shifting and flat-field alignment tools
├── dark_field.py       # dark-field FFT processing
├── utils.py            # shared utilities
└── _legacy.py          # compatibility imports for older notebooks/scripts
```

The public modules now contain the working implementations directly. `_legacy.py` remains as a small compatibility shim for older notebooks or scripts that imported from the pre-split module.

## Example imports

```python
from neutron_imaging_tools.normalization import normalize, minus_log
from neutron_imaging_tools.filtering import remove_gammas
from neutron_imaging_tools.radiography import import_radiography_tiff_groups
from neutron_imaging_tools.plotting import plot_image_comparison_row
```

## Development install

From this directory:

```bash
python -m pip install -e .
```

TomoPy is required when calling `remove_gammas`. Install TomoPy in the scientific Python/conda environment you use for reconstruction and imaging workflows.
