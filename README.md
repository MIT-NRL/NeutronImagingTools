# NeutronImagingTools

NeutronImagingTools is a Python package for neutron radiography and tomography workflows. It provides reusable tools for importing detector images, combining repeated measurements, removing detector artifacts, white- and dark-field normalization, image alignment, plotting, preprocessing, and reconstruction support.

The project is organized as small public modules so individual tools can be used independently or composed into complete radiography and tomography pipelines. Optional integrations provide accelerated filtering and reconstruction features when their external packages are available.

## Checkpoint and cluster workflows

[The workflow guide](docs/workflows.md) covers versioned JSON recipes, lossless
Zarr v3 stages, advanced preprocessing and center/roll estimation, resumable LEAP
slabs, and local/Slurm execution. Install optional support with
`pip install -e '.[workflow,advanced]'`. Radiography normalization can omit dark
fields; the tomography runner requires them. MAD adaptive remains the default
merge. TomoCuPy volume execution is not enabled yet.

## Package structure

```text
src/neutron_imaging_tools/
├── normalization.py    # transmission, ROI, dose, and background normalization
├── plotting.py         # image/profile plotting helpers
├── filtering.py        # gamma/zinger and spot-cleaning tools
├── merging.py          # repeated-image temporal combination methods
├── io.py               # TIFF loading/saving and tag helpers
├── radiography.py      # grouped radiography import and processing
├── reconstruction.py   # reconstruction-oriented helpers and future tools
├── alignment.py        # image shifting and flat-field alignment tools
├── dark_field.py       # dark-field FFT processing
├── utils.py            # shared utilities
└── _legacy.py          # compatibility imports for older notebooks/scripts
```

`_legacy.py` is retained as a compatibility shim for notebooks and scripts that imported from the original single-module implementation.

## Examples

```python
import neutron_imaging_tools as nit

# Combine repeated images.
combined = nit.merging.combine_images(
    image_stack,
    method="mad_adaptive",
)

# Selectively replace bright and dark detector outliers.
filtered = nit.filtering.remove_outliers(
    combined,
    size=5,
    dif="auto",
)

# Process grouped radiographs with matching sample, white, and dark methods.
processed = nit.radiography.process_radiography_groups(
    grouped_data,
    white=white_stack,
    dark=dark_stack,
    return_transmission=True,
)

# Prepare tomography data; omit diagnostics_dir to disable PNG diagnostics.
prepared = nit.reconstruction.prepare_tomography_data(
    tomography_data,
    beam_roi=[2000, 0, 2500, 200],
    stripe_kwargs={"snr": 2, "la_size": 163, "sm_size": 31},
    diagnostics_dir="diagnostics",
)

# Chunked reconstruction can save one FBP/iterative diagnostic slice per chunk.
result = nit.reconstruction.reconstruct_leap_volume(
    leap_model,
    prepared.projections,
    output_dir="reconstruction",
    diagnostics_dir="diagnostics",
)
```

## Installation

### Conda

Install the core package from the `seanfayfar` channel. The remaining runtime
dependencies are resolved from conda-forge:

```bash
conda install -c seanfayfar -c conda-forge neutron-imaging-tools
```

The current Conda recipe includes OpenCV for median filtering and Zarr 3
for checkpoints. Add TomoPy for methods that require it.

```bash
conda install -c conda-forge tomopy
```

LEAP is also optional. Its `leapctype` Python binding includes native C/C++ or
CUDA components, so install it separately using the
[upstream LEAP instructions](https://leapct.readthedocs.io/en/latest/install.html).
LEAP-dependent functions raise an `ImportError` with this guidance when it is
not available.

### pip

Install the latest release directly from GitHub:

```bash
python -m pip install git+https://github.com/MIT-NRL/NeutronImagingTools.git
```

Update an existing installation to the latest GitHub version:

```bash
python -m pip install --upgrade git+https://github.com/MIT-NRL/NeutronImagingTools.git
```

For development, clone the repository and install it in editable mode from the
repository root:

```bash
python -m pip install -e .
```

For staged processing, the GUI or the `neutron-imaging-run` CLI, install
`python -m pip install -e '.[workflow]'` to include Zarr 3. OpenCV is a core
dependency. TomoPy and LEAP are separate, method-specific installations.
Use the same version of the workflow package in the GUI and on compute nodes.
