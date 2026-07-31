# Changelog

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
