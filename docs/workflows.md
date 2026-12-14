# Reproducible checkpoint workflows

The new modules are `workflow`, `workflow_runner`, `advanced`, and `execution`.
Existing notebook helpers remain supported.

```bash
python -m pip install -e '.[workflow,advanced]'
```

Install LEAP and/or TomoPy separately in the execution environment. LEAP full
volumes require a functioning GPU in the current implementation. The GUI's
capability checks disable missing backends rather than changing algorithms.

## Save and execute

```python
from neutron_imaging_tools.workflow import default_recipe, save_recipe

recipe = default_recipe()
recipe['input'].update(projection_files=projection_paths,
                       white_files=white_paths, dark_files=dark_paths)
recipe['loading'].update(binning=[8, 8], stride=4)
recipe['geometry'].update(pixel_size_mm=0.16, center=255.3, roll_deg=0.12)
save_recipe(recipe, 'recipe.json')
```

The shared `io.read_tiff_image` maps uncompressed TIFFs read-only in their
native dtype, crops before accelerated `bin_2d_array_fast` binning, and casts
after averaging to float32. This avoids a full-detector float32 temporary while
preserving fractional means. Compressed decoding has an explicit allocation
bound; incomplete trailing bins are dropped. The workflow uses this reader,
including bounded row reads for references; provenance marker
`nit_tiff_fast_v1` prevents silent reuse of older loading checkpoints.

File order is acquisition order. Crop is `[y0,y1,x0,x1]` in native pixels;
binning is `[y,x]`. Geometry is in loaded detector coordinates, with zero-based
pixel centers and **loaded** pixel pitch in mm. Set `pixel_height_mm` for
anisotropic pixels. `center=None` explicitly uses the detector midpoint; automatic
estimation is a separate action, not an implicit side effect of running a recipe.
Manual `input.angles_deg` must match the original or selected file count. Otherwise
explicit ORNL motor-label TIFF metadata is required. White and dark are mandatory
for this tomography runner; `normalization.normalize(sample,white,dark=None)` and
radiography workflows independently support dark-optional preliminary reduction.

`input.angle_key` selects `auto` or an exact motor label: `SampleTheta1_VAL`,
`SampleTheta1_RVAL`, `SampleTheta2_VAL`, `SampleTheta2_RVAL`, `SampleTheta_VAL`,
`SampleTheta_RVAL`, or `RotationAngle`. Explicit selection never falls back to
another motor. `tiff_metadata(path)` returns all recognized values in
`angle_fields`. Auto preserves the original priority of stage 1 setpoint, generic
setpoint, then RotationAngle before considering additional fields. Set
`input.angle_unwrap=True` to explicitly unwrap stage values crossing 360°;
then `angle_scale` and `angle_offset_deg` transform either metadata or manual
angles. These selections and transforms are recorded with the checkpoint.
Repeated numeric angles must be selected or averaged before tomography, and
angles must progress monotonically after the requested transforms.

```bash
python -m neutron_imaging_tools.cli run recipe.json --run-dir results --until prepare
python -m neutron_imaging_tools.cli run recipe.json --run-dir results
python -m neutron_imaging_tools.cli inspect results/checkpoints --verify-data
```

Recipes use `neutron-imaging-tools/workflow-v1`. `validate_recipe`,
`scientific_recipe_hash`, `freeze_recipe`, and `migrate_recipe` support integration.
Migration preserves legacy settings and explicitly marks ambiguous inputs for
review. It never starts processing.

Preparation runs crop/bin → reference merge → optional matched NIT outlier
filtering on projections and merged white/dark → white/dark normalization →
optional dose correction → optional transmission outlier filtering → stripe
removal in transmission → optional projection denoising → minus-log → reconstruction.
MAD adaptive is the default repeated-image merge; blockwise reference merging
calibrates its global noise floor once, retaining whole-image behavior.
`preparation.reference_params` forwards method-specific options, including local
weight windows, clipping and edge guarding. Repeated white fields and dark fields
are merged separately; projections at different angles are never merged.

`preparation.outliers` controls matched filtering of projections and merged white
and dark references in raw detector counts, and
`preparation.normalized_outliers` independently controls filtering in transmission
units after normalization. Both default to disabled, permitting neither, either,
or both stages. Each uses the optimized `filtering.remove_outliers` implementation
with `backend="auto"` (OpenCV when supported, otherwise SciPy), `dif="auto"`,
`symmetric=True` and `threshold_mode="shared"`. Raw pre-normalization filtering
uses the native NIT defaults `size=5`, `threshold=8.0` (the sigma multiplier);
normalized filtering retains `size=3`, `threshold=5.0`. Saved explicit settings
are preserved. In an older GUI workspace, select **Kernel 5** and **Auto sigma 8**
to try the current raw defaults; no parameter set is a universal quality optimum. Explicit `dif` values must be positive and use the
selected stage's intensity units. Explicit SciPy, OpenCV and TomoPy backends are
also supported. Shared automatic thresholds are calibrated once from bounded
detector-row samples of up to eight frames distributed across the selected
acquisition. Each enabled domain has independent calibration; white and dark
thresholds are
calibrated independently from their merged reference images, using the same NIT
method, kernel and threshold policy as the projections. `per_image` instead
calibrates each projection separately. Checkpoint metadata records effective
settings, actual backend, calibration and per-frame diagnostics.

Denoisers
use full projection planes to avoid row-block seams. Stripe filters use all angles
for each row. Negative/near-zero transmissions are counted and clipped at 1e-6
only at minus-log. Nonpositive/nonfinite white-minus-dark support yields NaN
transmission. `normalization.normalize_for_processing` repairs only nonfinite
transmission using original finite neighbors in the same projection (5×5 median,
clipped at detector bounds), before dose or stripe processing. Unsupported
neighborhoods fail. Finite values remain unchanged, independently of the optional
normalized outlier filter. The policy participates in checkpoint identity and
per-frame cleanup counts/coordinates are committed as provenance. Historical
checkpoints preserve their original read-only provenance.

`advanced.preprocess_projections` exposes sorting, TomoPy Vo, Algotom
Fourier-wavelet, BM3DORNL streak/multiscale, and Fourier-SVD; optional libraries
raise explicit dependency errors. Method parameter dictionaries are forwarded to
the relevant implementation. `advanced.estimate_geometry` supplies robust
multi-pair center/roll diagnostics, phase correlation, and Vo center estimation.
`advanced.correct_detector_roll` returns transformed geometry and validity masks;
resampled data must not receive the same roll again in LEAP's model.

`workflow_runner.preview_recipe` produces real selected-height slices.
`reconstruct_recipe` runs LEAP FBP, RWLS (+ optional TV), SIRT, MLTR, or ASDPOCS in
padded slabs. Chunk size and padding are scientific settings, particularly for 3D
iterative regularizers: changing them changes identity. TomoPy supports slice
trials; TomoCuPy volume execution is deliberately unavailable until its adapter is
tested. Roll resampling is required for TomoPy trials.

Volumes record `(z,y,x)` `voxel_spacing_mm`, `index_origin`, the detector crop
offset, and physical `world_origin_mm` when native model sampling is available.
Anisotropic pitches apply independently to detector rows and columns. Apparent
roll is an in-plane axis slope; out-of-plane pitch and wobble remain unsupported.
LEAP native parallel FBP and its modular-beam slab adapter use different numerical
interpolation paths. A bounded anisotropic phantom measured about 1.1% relative
difference between those paths; an already modular rolled model differed by
0.05% between full and padded slab FBP. Slab size and padding therefore belong to
scientific identity; finite slabs with 3D regularization need adequate padding.

## Current validation

Prior validation: the full NIT suite passed **212 tests**, with **one skipped and three subtests**;
the GUI suite passed **149 tests and 52 subtests**. Both wheels built. A real
3×3-binned iPod preparation used six projections and all 15 white and 15 dark
frames with the native raw-filter defaults (kernel 5, automatic threshold, sigma
8). It completed and reopened at `runs/ipod-3x3-matched-filter-defaults` in the GUI
checkout. Five invalid pixels in the original merged references became zero in
the filtered references, with no detector mask and no interpolation. The GUI
reopened this preparation as current. This validates this acquisition and workflow,
not a universal image-quality optimum.

## Checkpoint contract

`StageStore` stores Zarr v3 with lossless Zstandard compression and CRC32C. SHA-256
identifies exact array bytes, metadata, and parent stage. Named Zarr dimensions
support xarray interpretation; xarray is not itself the storage format. Computed
float32 values are preserved bit for bit, including signed zeros and NaN payloads.
No quantization codec is used. Source TIFFs are read only and fully SHA-256 hashed
for resume identity, in addition to size/mtime consistency guards.

A writer publishes a stage atomically only after complete rectangular write
coverage, hashes, and metadata have been committed. Partial directories cannot
appear as completed checkpoints. Preparation stages are `references`, `normalized`,
and `preprocessed`. Enabling raw-count filtering adds `references_filtered`, whose
parent is `references`; `normalized` then has `references_filtered` as its parent.
Enabling transmission filtering adds a lossless `filtered`
stage between `normalized` and `preprocessed`; `normalized` retains the transmission
before this filter for comparisons. Disabled optional stages add no checkpoint or
metadata changes to existing disabled recipes. Attenuation and reconstruction stages include scientific
hashes. Completed `chunk-*` slabs survive interruption and can be reused. The
final volume is assembled into its own compressed stage; this deliberately costs
extra storage while retaining restart points. Interrupted active slabs are
recomputed. There is no automatic deletion of immutable checkpoints.

Old preparations that filtered projections only must be prepared again in a new
branch to obtain matched projection/reference filtering; reopening them preserves
their original arrays. Reusing a preparation directory with different source data or settings raises an
identity mismatch; choose a new directory to branch preparation. Geometry and
reconstruction variants reuse preparation with different hashed descendants.
Resume verifies payload checksums and raw-source hashes, which can take time for
large acquisitions. Source fingerprints are local shared-filesystem paths;
relocating data requires a new explicit request. The request's environment sidecar
records Python/package versions and hashes of the implementation files. Reproducing
an older run requires the corresponding software environment as well as settings.

Run directories use an exclusive writer lock across threads, processes, and
local/Slurm entry points. A concurrent writer fails before replacing status or
requests. Notebook `.npy` preprocessing caches now use schema 2 with source and
payload SHA-256 checksums; schema 1 caches must be rebuilt because they did not
record enough information to verify corruption. Legacy TIFF volume exports also
hash actual projection data, angles/model vectors, and completed output files.

## Local and Slurm execution

```python
from neutron_imaging_tools.execution import launch_local, submit_slurm

local = launch_local('recipe.json', 'results')
# Explicitly submit real work:
job = submit_slurm('recipe.json', 'results',
                   {'partition': 'mit_normal_gpu', 'cpus': 10, 'gpus': 1,
                    'memory_gb': 20, 'walltime': '05:00:00'})
```

Every attempt saves a separate validated, readonly recipe snapshot before queuing.
Changing the original file cannot change a pending request. Execution resources
are separate from scientific identity but are frozen in the snapshot and recorded.
Local execution uses a detached supervisor and durable exit status/logs;
`poll_local`/`cancel_local` operate on its attempt/status path. Slurm uses
`sbatch --parsable`, `squeue`, `sacct`, and `scancel`. `render_slurm_script` builds a
reviewable script without submitting. Resources and shell quoting are validated.
CLI SIGTERM/SIGINT requests checkpoint-aware cancellation between processing
units; native reconstruction calls finish their current unit before cancellation.

Local CPU execution caps the requested budget against affinity, Slurm and cgroup
availability, including numerical thread pools and Linux thread affinity.
Working-memory preflight and bounded processing tiles constrain planned working
sets; they are not a hard per-process OS RAM limit or GPU VRAM cap. Slurm job
requests retain their requested CPUs/memory rather than inheriting a smaller
parent GUI allocation, and generated scripts set thread-pool caps. Prepare jobs
can optionally request GPUs, stop after preparation, and resume completed stages.

A cached six-view iPod profile (3 × 3 binning, 30 reference frames, matched raw
filtering, no stripes/denoising) improved from 41.27 s to 25.75 s with the shared
reader and aligned checkpoint writes. All prepared arrays and angles were
bitwise identical; peak RSS was 418 MiB. Runs requested ten CPUs with outer pools
set to two and preceded the resource-budget decorator. This small profile is
not a full-acquisition benchmark; generated artifacts live in the GUI checkout’s
ignored `artifacts/loading-benchmark/` directory.

Both paths execute the same CLI/runner. Shared paths and an existing matching
Python environment must be accessible on compute nodes. No automatic environment
installation, remote staging, multi-node distribution, or queue profile discovery
is implied. Resource walltime/memory enforcement is provided by the scheduler.

## Upstream references

- [ORNL iMars3D design](https://imars3d.readthedocs.io/en/latest/developer/highlevel_design.html): JSON-described workflows and a separate execution engine.
- [TomoCuPy configuration source](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/config.py): sectioned `configparser` settings, not JSON checkpoints.
- [BM3DORNL API](https://bm3dornl.readthedocs.io/en/latest/): current streak removal and experimental multiscale processing.
- [Algotom ring methods](https://algotom.readthedocs.io/en/latest/toc/section4/section4_3.html): sorting, Fourier and wavelet approaches.
