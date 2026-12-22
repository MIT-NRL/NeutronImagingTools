# Changelog

## 0.2.10 - 2026-12-22

- Retain final prepared scans and reclaim shared preprocessing caches. Delete
  unused geometry attenuation caches individually.
- Report live Slurm runtime, failed nodes and exit details. Support excluding
  failed nodes from replacement jobs.

## 0.2.9 - 2026-12-18

- Fit five rigid pose parameters per parallel-beam projection with optional
  bounds from cylindrical wall tracking. Install the fast extra for fitting.
- Reuse registered transmission geometry in LEAP reconstruction and compatible
  TomoPy trials. Export pitch-free fits to HDF5 with h5py.
- Preserve native prepared attenuation and separate motion-corrected caches.

## 0.2.8 - 2026-12-18

- Support named TIFF fields, shared white-field registration and tomography
  preparation without dark fields.
- Separate reference merging from raw filtering and reuse completed RAM
  stages during the handoff to disk for geometry and reconstruction.

## 0.2.7 - 2026-12-17

- Share a local memory budget across imaging workflows, the launcher and its
  workers. Keep scheduler and low-memory safeguards in effect.
- Pass the remaining working allowance to denoisers so they can use the
  planned memory without charging the same image buffers twice.
- Read the Conda package name and version from the project metadata relative
  to the recipe directory.

## 0.2.5 - 2026-08-05

- Added an optional TIFF-loading progress switch and forwarded it through the
  tomography loader so noninteractive cluster jobs can suppress tqdm output
  while retaining ordinary status messages.

## 0.2.4 - 2026-08-05

- Added optional center-corrected/no-tilt versus tilt-corrected LEAP geometry
  diagnostics using one FBP slice.
- Added memory-bounded per-chunk FBP, iterative, and difference PNGs that retain
  only the middle 2-D FBP slice, with reconstruction settings, crop bounds, and
  quantitative difference metrics embedded in each figure.
- Added resumable diagnostic validation and chunk-boundary continuity screening
  as both PNG and JSON output.
- Expanded outlier figures with backend, filter size, threshold, sigma setting,
  and total/bright/dark corrected-pixel percentages.

## 0.2.3 - 2026-08-05

- Added `prepare_tomography_data` for the complete reference-merging, outlier
  filtering, normalization, stripe-removal, and attenuation pipeline, with
  white-field alignment remaining explicitly opt-in.
- Added optional headless PNG diagnostics for merged references, selected and
  worst-case outlier corrections, residual transmission outliers, dose
  normalization, stripe removal, and attenuation output.
- Added robust background-focused display scaling for dose and stripe panels,
  plus per-projection dose and outlier summary plots.

## 0.2.2 - 2026-08-05

- Added `reconstruct_leap_volume` for complete crop-aware LEAP reconstruction
  using padded chunks, with float32 TIFF export enabled by default and optional
  in-memory output.
- Added an atomic JSON progress manifest, validated chunk resume, configuration
  compatibility checks, and safe recovery from interrupted or corrupt output.
- Added chunk-level progress reporting and focused tests for fresh, resumed,
  interrupted, corrupt-output, incompatible-config, and in-memory runs.

## 0.2.1 - 2026-08-05

- Added callable LEAP regularization-filter factories so iterative filters are
  constructed against the active cropped model during chunk reconstruction.
- Added validation for filters bound to incompatible LEAP models and a clear
  error when filters are supplied to SIRT, which does not accept them.
- Added reconstruction tests covering RWLS, MLTR, ASDPOCS, FBP, SIRT, and
  padded chunk model binding.
- Isolated pytest from unrelated environment plugins and made the optional
  OpenCV comparison skip cleanly when that backend is unavailable.

## 0.2.0 - 2026-07-31

- Added `mad` and `mad_adaptive` repeated-image merging with matched sample,
  white-field, and dark-field processing.
- Added automatic symmetric bright/dark outlier removal with accelerated
  OpenCV, SciPy fallback, and TomoPy compatibility backends.
- Streamlined radiography and tomography reference preparation, filtering,
  alignment, and normalization while keeping white-field shifting opt-in.
- Added module-qualified package imports, updated examples, and expanded test
  coverage for merging, filtering, and processing workflows.

## 0.1.0 - 2026-06-03

- Created the installable `src`-layout package with a compatibility layer for
  notebooks and scripts using the original monolithic implementation.
- Added modular image I/O, normalization, plotting, alignment, dark-field,
  filtering, radiography, and shared utility APIs.
- Added grouped radiography TIFF import and processing workflows with metadata,
  cropping, binning, normalization, and attenuation support.
- Added tomography metadata, preprocessing, geometry, and chunked LEAP
  reconstruction helpers together with a reconstruction-tuning notebook.
