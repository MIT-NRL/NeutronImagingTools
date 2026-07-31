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
