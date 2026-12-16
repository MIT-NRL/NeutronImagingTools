# Radiograph denoising

`neutron_imaging_tools.denoising.denoise_image` processes a single finite 2D
frame and returns float32 in the same physical intensity units. It does not
clip negative transmission or transmission above one, and never mixes frames.
Use `return_diagnostics=True` for `(image, diagnostics)` including effective
parameters, backend/package version, sigma provenance and timing.

Methods are `none`, `bm3d_cpu`, `bm3d_gpu`, `nlm`, `wavelet` (BayesShrink),
`tv` (Chambolle), and `bilateral`. `validate_denoising(method, params)` checks
parameters without loading CUDA. `denoising_capabilities()` probes installed
packages; GPU runtime availability is checked only when executing GPU BM3D.

Install CPU BM3D with `pip install '.[denoise]'`. GPU BM3D requires
`pip install '.[denoise-gpu]'` and a CuPy package compatible with your CUDA
runtime (for example cupy-cuda12x). Missing GPU dependencies/runtime cause a
clear error; GPU requests never silently fall back to CPU.

All methods except `none` accept `sigma=None` (or `"auto"`) and `strength=1`.
Sigma is the noise standard deviation **in input image units**, including
normalized transmission units when applicable. Strength multiplies sigma.
Auto uses scikit-image's robust wavelet MAD estimate on at most approximately
512-by-512 decimated pixels. Spatially correlated noise and decimation can bias
this estimate; measure sigma explicitly for quantitative work. NLM's default
`h` is 0.8 times effective sigma, TV's default `weight` equals effective sigma,
and bilateral's default `sigma_color` equals effective sigma. Explicit `h`,
`weight`, and `sigma_color` override those derived controls.

CPU BM3D uses bm3dornl's two-pass **generic** 2D Rust implementation. Its
internal min/max normalization requires conversion of sigma by the input
range. It does not invoke streak or ring correction. GPU BM3D uses bm3d_cupy;
these are distinct implementations and numerical agreement is not promised.

Memory estimates account for image buffers and BM3D patch/candidate groups.
The application planner passes each worker its share of remaining memory
using `memory_budget_mb` and `planned_headroom=True`. The planner accounts
for application and worker memory before assigning shares. Low-memory and
scheduler checks still apply. Standalone calls retain their availability check. GPU execution additionally checks VRAM and `chunk_size`; host and device budgets are independent.
Estimates are conservative planning bounds, not allocator guarantees. CPU BM3D estimates reflect bm3dornl 0.12.1 streaming candidate matching:
full-image buffers plus per-Rayon-worker tiled accumulation, bounded match
groups and transform caches. It does not allocate a reference-by-candidate
distance matrix. `RAYON_NUM_THREADS` and `BM3D_TRANSFORM_CACHE_CAPACITY`
are included in the estimate. Resource-scoped preview and reduction jobs
start a native worker with the current CPU budget and reuse it across frames
and stripe rows. This keeps an earlier job's Rayon pool out of later jobs.
Reduce
image size or GPU chunk size on failure; automatic image tiling is deliberately
not performed because naive tile seams alter denoising. Native calls only
observe cancellation before and after execution.
