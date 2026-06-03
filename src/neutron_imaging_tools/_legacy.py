import os
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import imageio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.patches as patches
from mpl_toolkits.axes_grid1 import make_axes_locatable
from skimage import draw
import lmfit as lm
from skimage import filters
from skimage.measure import regionprops
import tifffile
from tqdm.notebook import tqdm


def normalize(proj,white,dark):
    return (proj - dark) / (white - dark)

def normalize_roi(proj,roi_window={
    'xstart':0,
    'ystart':0,
    'xwidth':100,
    'yheight':100,
},function=None):
    '''
    normalizes the projection intensity by the white beam intensity

    window = {"xstart":value, 
            "ystart":value,
            "xwidth":value,
            "yheight":value
            }
    '''
    function = np.mean if function is None else function
    
    bkg_value = function(proj[roi_window['ystart']:roi_window['ystart']+roi_window['yheight'],roi_window['xstart']:roi_window['xstart']+roi_window['xwidth']])
    projection_norm = proj / bkg_value
    print(f"Projection normalization value: {bkg_value}")


    return projection_norm

def normalize_auto_background(projection, circle_radius=850, function=None, print_figure=False):
    """
    Normalize projection by estimating background transmission outside the disk sample.
    """
    function = np.mean if function is None else function

    sample_center = find_center(-projection)

    # Ensure integer center coordinates
    sample_center = tuple(map(int, sample_center))

    # Create mask safely within image bounds
    rr, cc = draw.disk(sample_center, circle_radius, shape=projection.shape)
    mask_array = np.zeros_like(projection, dtype=bool)
    mask_array[rr, cc] = True

    # Mask bottom portion as well
    rect_top = int(sample_center[0] + circle_radius * 0.63)
    rect_top = max(0, min(rect_top - 400, projection.shape[0]))
    mask_array[rect_top:, :] = True

    # Apply mask after all edits are complete
    data_mask = np.ma.array(projection, mask=mask_array)

    if print_figure:
        plot_image(data_mask,vmin=0,vmax=1)

    bkg_value = function(data_mask)
    print(f"transmission value: {bkg_value}")

    projection_norm = projection / bkg_value
    return projection_norm

def minus_log(proj):
    return -np.log(proj)

def correct_image_hydrogen2(data,dark,white,apply_correction=True):
    
    trans_image = (data - dark) / (white - dark)

    sample_center = find_center(-trans_image)

    circle_radius = 800
    mask_region = draw.disk(sample_center,circle_radius)
    mask_array = np.zeros_like(trans_image,dtype=bool)
    mask_array[mask_region] = True
    data_mask = np.ma.array(trans_image,mask=mask_array)
    
    rect_top = int(sample_center[0] + circle_radius * 0.63)  # Start cutting from halfway down

    
    # Remove the rectangular section from the bottom of the circle
    # mask_array[rect_top:rect_bottom, rect_left:rect_right] = False
    mask_array[rect_top-400:-1,:] = True

    
    bkgValue = np.mean(data_mask)
    print(f"trasmission value value: {bkgValue}")
    corr_trans_image = trans_image - apply_correction*(bkgValue - 1)
    
    return -np.log(corr_trans_image)
    # return (data - dark) / (white - dark)

def correct_image_hydrogen(data,dark,white):
    
    profilebkg = {'xstart':0,
            'ystart':10,
            'xwidth':1000,
            'yheight':1500,
             }
    
    trans_image = (data - dark) / (white - dark)
    dataROIbkg = trans_image[profilebkg['ystart']:profilebkg['ystart']+profilebkg['yheight'],profilebkg['xstart']:profilebkg['xstart']+profilebkg['xwidth']]
    bkgValue = np.mean(dataROIbkg)
    print(f"bkg value: {bkgValue}")
    corr_trans_image = trans_image - (bkgValue - 1)
    
    return -np.log(corr_trans_image)
    # return (data - dark) / (white - dark)


def normalize_dose(projection,white,window,function=None):
    '''
    normalizes the projection intensity by the white beam intensity

    window = {"xstart":value, 
            "ystart":value,
            "xwidth":value,
            "yheight":value
            }
    '''
    function = np.mean if function is None else function
    
    proj_int = function(projection[window['ystart']:window['ystart']+window['yheight'],window['xstart']:window['xstart']+window['xwidth']])
    white_int = function(white[window['ystart']:window['ystart']+window['yheight'],window['xstart']:window['xstart']+window['xwidth']])

    correction = proj_int/white_int
    
    projection_norm = projection / correction
    projection_norm_int = function(projection_norm[window['ystart']:window['ystart']+window['yheight'],window['xstart']:window['xstart']+window['xwidth']])
    print(f"Projection value: {proj_int}, white value: {white_int}, correction: {correction}, normalized value: {projection_norm_int}")

    return projection_norm



def correct_image(data,dark,white):
    return -np.log((data - dark) / (white - dark))
    # return (data - dark) / (white - dark)


from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import matplotlib.colors as colors
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np


from pathlib import Path
from typing import Optional, Union, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.image import AxesImage
from mpl_toolkits.axes_grid1 import make_axes_locatable


def plot_image(
    image: np.ndarray,
    *,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    title: Optional[str] = None,
    cmap: str = "viridis",
    save_fig: Optional[Union[str, Path]] = None,
    show_colorbar: bool = True,
    dpi: int = 500,
    **imshow_kwargs,
) -> Tuple[plt.Figure, plt.Axes, AxesImage]:
    """
    Create an interactive Matplotlib image plot with optional saving.

    Parameters
    ----------
    image : np.ndarray
        2D image data.
    vmin, vmax : float, optional
        Color scaling limits.
    title : str, optional
        Figure title.
    cmap : str
        Matplotlib colormap.
    save_fig : str or Path, optional
        Save figure to disk if provided.
        Parent directories are created automatically.
    show_colorbar : bool
        Display a colorbar.
    dpi : int
        DPI for saved figure.
    **imshow_kwargs
        Additional keyword arguments passed to `imshow`.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure handle.
    ax : matplotlib.axes.Axes
        Axes handle.
    im : matplotlib.image.AxesImage
        Image artist (useful for widgets).
    """
    fig, ax = plt.subplots()

    # Normalize only if requested
    norm = None
    if vmin is not None or vmax is not None:
        norm = colors.Normalize(vmin=vmin, vmax=vmax)

    im = ax.imshow(
        image,
        cmap=cmap,
        norm=norm,
        **imshow_kwargs,
    )

    if title:
        ax.set_title(title)

    if show_colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.25)
        plt.colorbar(im, cax=cax)

    plt.tight_layout()

    if save_fig is not None:
        save_path = Path(save_fig)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi)

    # Intentionally do NOT close the figure
    plt.show()

    return fig, ax, im


def plot_image_comparison_row(
    original: np.ndarray,
    cleaned: np.ndarray,
    *,
    title: Optional[str] = None,
    cmap_main: str = "viridis",
    cmap_diff: str = "coolwarm",
    save_fig: Optional[Union[str, Path]] = None,
    dpi: int = 300,
):
    """
    Plot original, cleaned, and difference images in a 1x3 row.
    Difference is computed as (cleaned - original).
    """
    difference = cleaned - original
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    panels = (
        (original, "Original", cmap_main),
        (cleaned, "Cleaned", cmap_main),
        (difference, "Difference (cleaned - original)", cmap_diff),
    )

    for ax, (img, panel_title, cmap) in zip(axes, panels):
        im = ax.imshow(img, cmap=cmap)
        ax.set_title(panel_title)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.12)
        plt.colorbar(im, cax=cax)

    fig.tight_layout()

    if title:
        # Keep the figure title clear of subplot titles after tight_layout.
        supt = fig.suptitle(title, y=0.99)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_h = fig.bbox.height

        axes_top_px = max(ax.get_position().y1 for ax in axes) * fig_h
        panel_title_top_px = axes_top_px
        for ax in axes:
            text = ax.title
            if text is not None and text.get_text():
                panel_title_top_px = max(
                    panel_title_top_px,
                    text.get_window_extent(renderer=renderer).y1,
                )

        title_bbox = supt.get_window_extent(renderer=renderer)
        target_gap_px = 10.0
        delta_px = (panel_title_top_px + target_gap_px) - title_bbox.y0
        new_y = supt.get_position()[1] + (delta_px / fig_h)
        supt.set_y(min(0.995, max(0.0, new_y)))

    if save_fig is not None:
        save_path = Path(save_fig)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi)

    plt.show()
    return fig, axes


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import colors
from mpl_toolkits.axes_grid1 import make_axes_locatable

def plot_profiles(image: np.ndarray,
                  profiles: list,
                  save_fig: str = None,
                  vmin: float = None,
                  vmax: float = None,
                  return_profiles: bool = False):
    """
    Plot image data with arbitrary number of ROIs and their integrated profiles.

    Parameters
    ----------
    image : np.ndarray
        2D image array to be analyzed.
    profiles : list of dict
        List of dictionaries defining ROIs.
        Each dict must have:
            'xstart', 'ystart', 'xwidth', 'yheight', 'direction' ('horizontal' or 'vertical')
    save_fig : str, optional
        If provided, saves the figure to this path.
    vmin, vmax : float, optional
        Color scale limits for the image display.
    return_profiles : bool, optional
        If True, returns a list of (x, y) profile arrays for further analysis.

    Returns
    -------
    extracted_profiles : list of tuples (only if return_profiles=True)
        List of (x, y) arrays for each ROI.
    """
    if image is None:
        raise ValueError("Input 'image' must be provided as a numpy array.")
        
    if not isinstance(profiles, list) or len(profiles) == 0:
        raise ValueError("'profiles' must be a non-empty list of profile dictionaries.")
    
    n_profiles = len(profiles)
    fig, axs = plt.subplots(n_profiles + 1, 1, figsize=(6, 3 * (n_profiles + 1)),
                            gridspec_kw={'height_ratios': [0.5] + [0.25] * n_profiles})

    # Always make axs a list
    if not isinstance(axs, (list, np.ndarray)):
        axs = [axs]

    color_map = 'viridis'
    roi_colors = ['red', 'orange', 'blue', 'green', 'purple', 'cyan', 'magenta', 'yellow']

    # Plot the main image
    im = axs[0].imshow(image, cmap=color_map, norm=colors.Normalize(vmin=vmin, vmax=vmax))
    divider = make_axes_locatable(axs[0])
    cax = divider.append_axes("right", size="5%", pad=0.25)
    plt.colorbar(im, cax=cax)

    axs[0].set_title('Image with ROIs', fontweight='bold', fontsize=14)

    extracted_profiles = []

    for idx, profile in enumerate(profiles):
        if 'direction' not in profile or profile['direction'] not in ['horizontal', 'vertical']:
            raise ValueError(f"Profile {idx+1} must specify 'direction' as 'horizontal' or 'vertical'.")

        color = roi_colors[idx % len(roi_colors)]

        rect = patches.Rectangle(
            (profile['xstart'], profile['ystart']),
            profile['xwidth'], profile['yheight'],
            linewidth=1.5, edgecolor=color, facecolor='none'
        )
        axs[0].add_patch(rect)

        data_roi = image[
            profile['ystart']:profile['ystart'] + profile['yheight'],
            profile['xstart']:profile['xstart'] + profile['xwidth']
        ]

        # Integration based on direction
        if profile['direction'] == 'horizontal':
            profile_data = np.mean(data_roi, axis=0)
            x_vals = np.arange(profile_data.size)
            axs[idx + 1].plot(x_vals, profile_data, color=color)
            axs[idx + 1].set_xlabel('Horizontal pixel')
        else:  # vertical
            profile_data = np.mean(data_roi, axis=1)
            x_vals = np.arange(profile_data.size)
            axs[idx + 1].plot(x_vals, profile_data, color=color)
            axs[idx + 1].set_xlabel('Vertical pixel')

        axs[idx + 1].set_ylabel('Relative intensity')
        axs[idx + 1].set_title(f'ROI {idx + 1} ({profile["direction"].capitalize()})')
        axs[idx + 1].grid(alpha=0.3)

        # Store profiles if needed
        profile_array = np.column_stack((x_vals, profile_data))
        extracted_profiles.append(profile_array)

    axs[0].set_xlim(0, image.shape[1])
    axs[0].set_ylim(image.shape[0], 0)

    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=500)
    plt.show()

    if return_profiles:
        return extracted_profiles


def plot_image_zoomed(image:np.ndarray,
                      vmin:float,
                      vmax:float,
                      xlim:list=None,
                      ylim:list=None,
                      norm:float=1,
                      save_fig:str=None):
    fig, ax = plt.subplots()

    color_map = 'viridis'

    # data = YT_avg[500:2250,1000:2800]
    data = image/norm#[700:2250,1200:2900]
    im = ax.imshow(data, cmap=color_map,norm=colors.Normalize(vmin=vmin,vmax=vmax))
    
    # rect1 = patches.Rectangle((xstart1,ystart1),xwidth1,yheigh1,linewidth=1, edgecolor='r', facecolor='none')
    # ax[0].add_patch(rect1)
    # rect2 = patches.Rectangle((xstart2,ystart2),xwidth2,yheigh2,linewidth=1, edgecolor='orange', facecolor='none')
    # ax[0].add_patch(rect2)
    
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.25)
    bar = plt.colorbar(im,cax=cax)

    if xlim != None:
        ax.set_xlim(xlim[0],xlim[1])
    if ylim != None:
        ax.set_ylim(ylim[1],ylim[0])

    ax.set_title(sample_str,weight='bold',fontsize=14)
    
    
    plt.tight_layout()
    if save_fig != None:
        plt.savefig(f'./Figures2/{save_fig}.svg')#,dpi=1500)#,transparent=True)
    plt.show()

from skimage import filters, measure
import numpy as np

def find_center(image, use_largest=True, weighted=False):
    threshold_value = filters.threshold_otsu(image)
    binary = image > threshold_value

    labeled = measure.label(binary)
    props = measure.regionprops(labeled, intensity_image=image)

    if not props:
        raise ValueError("No foreground region found in image.")

    if use_largest:
        region = max(props, key=lambda p: p.area)
    else:
        region = props[0]

    center = region.weighted_centroid if weighted else region.centroid
    return tuple(map(int, center))
    return tuple(map(int, region.centroid))

def get_tiff_tags(file):
    tif_tags = {}
    with tifffile.TiffFile(file) as tif:
        for tag in tif.pages[0].tags.values():
            name, value = tag.name, tag.value
            tif_tags[name] = value
    return tif_tags


def _extract_first_float(value):
    """
    Extract numeric value from a TIFF tag payload.

    Preference order:
      1) numeric found in the last ':' segment (matches old split(':')[-1] behavior)
      2) otherwise, last numeric token in the full string
    Returns NaN if no number is found.
    """
    import re

    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    pattern = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    s = str(value).strip()

    # Prefer trailing payload after last ":" when available.
    if ":" in s:
        tail = s.rsplit(":", 1)[-1]
        matches_tail = re.findall(pattern, tail)
        if matches_tail:
            return float(matches_tail[-1])

    matches = re.findall(pattern, s)
    return float(matches[-1]) if matches else np.nan


def _normalize_text(value):
    import re

    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _infer_tag_key_map(first_tags, metadata_fields):
    """
    Infer which TIFF tag key corresponds to each metadata field.

    `metadata_fields` format:
    {
      "angle": ["angle", "rotation", "theta"],
      "reactor_power_thm": ["reactor", "thermal", "thm"]
    }
    """
    key_map = {field: None for field in metadata_fields}
    tag_items = list(first_tags.items())

    # Score every (field, tag) pair by keyword matches.
    # Then assign tags greedily so one tag is not reused for multiple fields.
    scores = []
    for field, keywords in metadata_fields.items():
        keywords_norm = [k for k in (_normalize_text(k) for k in keywords) if k]
        for tag_key, tag_val in tag_items:
            haystack = _normalize_text(f"{tag_key} {tag_val}")

            matched = 0
            bonus = 0
            for kw in keywords_norm:
                if kw in haystack:
                    matched += 1
                    # Reward exact token matches ("6" should match token 6, etc.)
                    if f" {kw} " in f" {haystack} ":
                        bonus += 1

            if matched > 0:
                # Sort priority: most matched keywords, then exact-token bonus
                scores.append((field, tag_key, matched, bonus))

    # Highest score first
    scores.sort(key=lambda x: (x[2], x[3]), reverse=True)

    used_tags = set()
    for field, tag_key, matched, _bonus in scores:
        if key_map[field] is not None:
            continue
        if tag_key in used_tags:
            continue
        key_map[field] = tag_key
        used_tags.add(tag_key)

    return key_map


def import_tiff_stack(
    data_dir,
    file_pattern="*.tif",
    crop_region=None,
    binning=(1, 1),
    use_fast_binning=True,
    ncore=None,
    file_workers=1,
    skip_files=1,
    max_files=None,
    dtype=np.uint16,
    include_tags=True,
    metadata_fields=None,
    print_preview=False,
    require_confirm=False,
):
    """
    Generic TIFF stack importer for projections/white fields/backgrounds.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing files.
    file_pattern : str
        Glob pattern (e.g. "StackTomo*.tif", "WhiteField*.tif").
    crop_region : slice/tuple, optional
        Region applied as image[crop_region]. If None, full image is used.
    binning : tuple[int, int]
        Binning factors passed to bin_2d_array.
    use_fast_binning : bool
        If True, use bin_2d_array_fast (Numba-accelerated with fallback).
        If False, use bin_2d_array.
    ncore : int or None
        Number of CPU threads used by bin_2d_array_fast when enabled.
    file_workers : int
        Number of threads for file-level parallel loading/binning.
        Use 1 for sequential behavior.
    skip_files : int
        Keep every Nth file.
    max_files : int or None
        Max number of selected files after skipping.
    dtype : numpy dtype
        Output dtype for image stack.
    include_tags : bool
        Collect all TIFF tags for each file.
    metadata_fields : dict or None
        Dict of metadata field -> list of keywords used to find matching tags.
        Matching is text-based and does not rely on fixed numeric tag IDs.
    print_preview : bool
        Print selected file path info, stack shape, and size before loading.
    require_confirm : bool
        If True, asks user to confirm before loading.

    Returns
    -------
    stack : np.ndarray
        Loaded stack with shape (N, H, W).
    metadata : dict
        Includes: files, tif_tags (optional), tag_key_map (first-file preview),
        matched_tag_key_per_file, and one array per metadata field.
    """
    data_dir = Path(data_dir)
    if skip_files < 1:
        raise ValueError("skip_files must be >= 1")
    if file_workers < 1:
        raise ValueError("file_workers must be >= 1")

    files = sorted(data_dir.glob(file_pattern))[::skip_files]
    if max_files is not None:
        files = files[:max_files]

    if len(files) == 0:
        raise FileNotFoundError(
            f"No files found in '{data_dir}' matching pattern '{file_pattern}'"
        )

    bin_fn = bin_2d_array_fast if use_fast_binning else bin_2d_array

    sample = imageio.imread(files[0])
    sample_proc = sample[crop_region] if crop_region is not None else sample
    if use_fast_binning:
        sample_proc = bin_fn(sample_proc, binning, ncore=ncore)
    else:
        sample_proc = bin_fn(sample_proc, binning)

    num_files = len(files)
    stack_shape = (num_files,) + sample_proc.shape
    stack = np.zeros(stack_shape, dtype=dtype)

    metadata = {"files": files, "tag_key_map": {}}
    if include_tags:
        metadata["tif_tags"] = []

    if metadata_fields is None:
        metadata_fields = {
            "angle": ["angle", "rotation", "theta"],
            "reactor_power_thm": ["reactor", "thermal", "thm"],
            "reactor_power_6": ["reactor", "power", "6"],
        }

    first_tags = get_tiff_tags(files[0]) if (include_tags or metadata_fields) else {}
    if metadata_fields:
        # Preview mapping from first file for visibility, but extraction below
        # re-matches tags on each file to avoid dependence on fixed tag IDs.
        metadata["tag_key_map"] = _infer_tag_key_map(first_tags, metadata_fields)
        metadata["matched_tag_key_per_file"] = []
        for field in metadata_fields:
            metadata[field] = np.full(num_files, np.nan, dtype=float)

    if print_preview:
        total_input_bytes = sum(f.stat().st_size for f in files)
        print(f"Pattern: {file_pattern}")
        print(f"Directory: {data_dir}")
        print(f"Files selected: {num_files}")
        print(f"First file: {files[0]}")
        print(f"Last file: {files[-1]}")
        print(f"Output stack shape: {stack_shape}, dtype={np.dtype(dtype)}")
        print(f"Estimated output stack size: {stack.nbytes / (1024**3):.3f} GB")
        print(f"Total input file size: {total_input_bytes / (1024**3):.3f} GB")
        if metadata_fields:
            print(f"Inferred tag key map: {metadata['tag_key_map']}")

    if require_confirm:
        proceed = input("Proceed with import? (y/n): ").strip().lower()
        if proceed != "y":
            print("Import cancelled.")
            return None, metadata

    def _process_one(index_file):
        i, file = index_file
        image = imageio.imread(file)
        image = image[crop_region] if crop_region is not None else image
        if use_fast_binning:
            # Avoid oversubscription when using file-level threads.
            local_ncore = 1 if file_workers > 1 else ncore
            binned = bin_fn(image, binning, ncore=local_ncore)
        else:
            binned = bin_fn(image, binning)

        tags = None
        if include_tags or metadata_fields:
            tags = get_tiff_tags(file)
        return i, binned, tags

    file_iter = list(enumerate(files))
    if file_workers == 1:
        results_iter = map(_process_one, file_iter)
    else:
        executor = ThreadPoolExecutor(max_workers=file_workers)
        results_iter = executor.map(_process_one, file_iter)

    try:
        for i, binned, tags in tqdm(results_iter, total=num_files):
            stack[i, :, :] = binned.astype(dtype, copy=False)

            if include_tags:
                metadata["tif_tags"].append(tags)

            if metadata_fields:
                file_key_map = _infer_tag_key_map(tags, metadata_fields)
                metadata["matched_tag_key_per_file"].append(file_key_map)

                for field, tag_key in file_key_map.items():
                    if tag_key is None:
                        continue
                    metadata[field][i] = _extract_first_float(tags.get(tag_key))
    finally:
        if file_workers != 1:
            executor.shutdown(wait=True)

    return stack, metadata


def _parse_uid_indexed_tiff_stem(stem):
    """
    Parse stems like ``ScanName_ab12cd34_0007``.

    Returns
    -------
    dict or None
        {
            "scan_name": str,
            "uid": str,
            "image_index": int,
        }
        Returns None when the stem does not match the expected pattern.
    """
    import re

    match = re.match(r"^(?P<scan_name>.+)_(?P<uid>[0-9a-fA-F]{8})_(?P<image_index>\d+)$", str(stem))
    if match is None:
        return None

    parsed = match.groupdict()
    parsed["uid"] = parsed["uid"].lower()
    parsed["image_index"] = int(parsed["image_index"])
    return parsed


def _natural_sort_key(value):
    """
    Return a natural-sort key so strings like 20 come before 120.
    """
    import re

    parts = re.split(r"(\d+)", str(value))
    return tuple(int(part) if part.isdigit() else part.lower() for part in parts)


def _build_grouped_tiff_key(
    file,
    data_dir,
    group_by="name_uid",
    include_parent_folder=False,
    parsed_name=None,
):
    if parsed_name is None:
        parsed_name = _parse_uid_indexed_tiff_stem(file.stem)

    if parsed_name is None:
        scan_name = file.stem
        uid = None
    else:
        scan_name = parsed_name["scan_name"]
        uid = parsed_name["uid"]

    if group_by == "name_uid":
        key = scan_name if uid is None else f"{scan_name}_{uid}"
    elif group_by == "name":
        key = scan_name
    elif group_by == "uid":
        key = uid if uid is not None else file.stem
    elif group_by == "stem":
        key = file.stem
    else:
        raise ValueError("group_by must be 'name_uid', 'name', 'uid', or 'stem'")

    if include_parent_folder:
        relative_parent = file.parent.relative_to(data_dir)
        if str(relative_parent) != ".":
            key = f"{relative_parent.as_posix()}/{key}"

    return key


def _matches_grouped_tiff_patterns(file, data_dir, parsed_name=None, patterns=None):
    import fnmatch

    if not patterns:
        return False

    if isinstance(patterns, str):
        patterns = [patterns]

    scan_name = file.stem if parsed_name is None else parsed_name["scan_name"]
    candidates = [
        str(scan_name),
        str(file.stem),
        file.name,
        file.relative_to(data_dir).as_posix(),
    ]
    candidates = [candidate.lower() for candidate in candidates]

    for pattern in patterns:
        pattern_lower = str(pattern).lower()
        for candidate in candidates:
            if fnmatch.fnmatch(candidate, pattern_lower):
                return True
    return False


def import_radiography_tiff_groups(
    data_dir,
    file_pattern="*.tif",
    recursive=False,
    crop_region=None,
    binning=(1, 1),
    use_fast_binning=True,
    ncore=None,
    file_workers=1,
    skip_files=1,
    max_files=None,
    dtype=None,
    include_tags=True,
    metadata_fields=None,
    group_by="name_uid",
    include_parent_folder=None,
    include_name_patterns=None,
    exclude_name_patterns=("WhiteField*", "DarkField*"),
    group_key_func=None,
    stack_images=True,
    print_preview=False,
    require_confirm=False,
):
    """
    Import radiography TIFF files into grouped exposure series.

    This is designed for datasets where each exposure filename follows a pattern
    such as ``SampleName_ab12cd34_0000.tif``. The 8-character UID lets repeated
    scans keep the same scan name without overwriting previous files.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing TIFF files.
    file_pattern : str, default "*.tif"
        Glob pattern used to find files.
    recursive : bool, default False
        If True, search subdirectories with ``rglob``.
    crop_region : slice/tuple, optional
        Region applied as ``image[crop_region]``.
    binning : tuple[int, int], default (1, 1)
        Binning factors passed to ``bin_2d_array`` or ``bin_2d_array_fast``.
    use_fast_binning : bool, default True
        If True, use ``bin_2d_array_fast`` when available.
    ncore : int or None, optional
        CPU threads used by ``bin_2d_array_fast``.
    file_workers : int, default 1
        Number of file-level worker threads.
    skip_files : int, default 1
        Keep every Nth file after sorting.
    max_files : int or None, optional
        Maximum number of files to keep after skipping.
    dtype : numpy dtype or None, optional
        Output dtype for imported images. If None, preserve the processed dtype.
    include_tags : bool, default True
        Collect TIFF tags for every file.
    metadata_fields : dict or None, optional
        Dict mapping field name to text keywords used to infer the matching TIFF
        tag on each file. Matching does not depend on fixed numeric tag IDs.
    group_by : {"name_uid", "name", "uid", "stem"}, default "name_uid"
        Grouping rule for files after parsing the stem.
    include_parent_folder : bool or None, optional
        If True, prefix group keys with the relative parent directory.
        If None, defaults to ``recursive``.
    include_name_patterns : str or list[str] or None, optional
        Optional wildcard pattern or list of patterns used to keep only matching
        scan names, stems, filenames, or relative paths.
    exclude_name_patterns : str or list[str] or None, optional
        Wildcard patterns used to skip files before grouping. By default,
        ``WhiteField*`` and ``DarkField*`` are excluded.
    group_key_func : callable or None, optional
        Optional custom grouping function called as
        ``group_key_func(file=file, parsed_name=parsed_name, data_dir=data_dir)``.
    stack_images : bool, default True
        If True, convert each group's image list to an array with shape
        ``(N, H, W)``.
    print_preview : bool, default False
        Print file and grouping summary before import.
    require_confirm : bool, default False
        If True, asks the user to confirm before loading.

    Returns
    -------
    dict
        Dictionary keyed by group name. Each group contains:
        ``scan_name``, ``images``, ``files``, ``uids``, ``image_index``,
        ``tif_tags`` (optional), and one list/array per requested metadata field.
    """
    data_dir = Path(data_dir)
    if skip_files < 1:
        raise ValueError("skip_files must be >= 1")
    if file_workers < 1:
        raise ValueError("file_workers must be >= 1")

    if include_parent_folder is None:
        include_parent_folder = recursive

    finder = data_dir.rglob if recursive else data_dir.glob
    candidate_files = sorted(
        finder(file_pattern),
        key=lambda file: _natural_sort_key(file.relative_to(data_dir).as_posix()),
    )[::skip_files]
    files = []
    skipped_files = []
    for file in candidate_files:
        parsed_name = _parse_uid_indexed_tiff_stem(file.stem)

        if include_name_patterns and not _matches_grouped_tiff_patterns(
            file,
            data_dir,
            parsed_name=parsed_name,
            patterns=include_name_patterns,
        ):
            skipped_files.append(file)
            continue

        if exclude_name_patterns and _matches_grouped_tiff_patterns(
            file,
            data_dir,
            parsed_name=parsed_name,
            patterns=exclude_name_patterns,
        ):
            skipped_files.append(file)
            continue

        files.append(file)

    if max_files is not None:
        files = files[:max_files]

    if len(files) == 0:
        raise FileNotFoundError(
            f"No files found in '{data_dir}' matching pattern '{file_pattern}'"
        )

    if metadata_fields is None:
        metadata_fields = {
            "exposure_time": ["acquire", "exposure", "time"],
            "reactor_power": ["reactor", "thermal", "power", "thm"],
        }

    group_preview = {}
    for file in files:
        parsed_name = _parse_uid_indexed_tiff_stem(file.stem)
        if group_key_func is not None:
            group_key = group_key_func(file=file, parsed_name=parsed_name, data_dir=data_dir)
        else:
            group_key = _build_grouped_tiff_key(
                file,
                data_dir,
                group_by=group_by,
                include_parent_folder=include_parent_folder,
                parsed_name=parsed_name,
            )

        if group_key not in group_preview:
            group_preview[group_key] = 0
        group_preview[group_key] += 1

    sample = imageio.imread(files[0])
    sample_proc = sample[crop_region] if crop_region is not None else sample
    if use_fast_binning:
        sample_proc = bin_2d_array_fast(sample_proc, binning, ncore=ncore)
    else:
        sample_proc = bin_2d_array(sample_proc, binning)

    if print_preview:
        total_input_bytes = sum(f.stat().st_size for f in files)
        print(f"Pattern: {file_pattern}")
        print(f"Directory: {data_dir}")
        print(f"Recursive: {recursive}")
        print(f"Files selected: {len(files)}")
        print(f"Files skipped by filters: {len(skipped_files)}")
        print(f"Groups inferred: {len(group_preview)}")
        print(f"First file: {files[0]}")
        print(f"Last file: {files[-1]}")
        print(f"Processed image shape: {sample_proc.shape}")
        print(f"Total input file size: {total_input_bytes / (1024**3):.3f} GB")
        if include_name_patterns:
            print(f"Include patterns: {include_name_patterns}")
        if exclude_name_patterns:
            print(f"Exclude patterns: {exclude_name_patterns}")
        for group_key, count in sorted(group_preview.items(), key=lambda item: _natural_sort_key(item[0])):
            print(f"  {group_key}: {count} file(s)")

    if require_confirm:
        proceed = input("Proceed with import? (y/n): ").strip().lower()
        if proceed != "y":
            print("Import cancelled.")
            return {}

    bin_fn = bin_2d_array_fast if use_fast_binning else bin_2d_array

    def _process_one(index_file):
        i, file = index_file
        parsed_name = _parse_uid_indexed_tiff_stem(file.stem)

        image = imageio.imread(file)
        image = image[crop_region] if crop_region is not None else image
        if use_fast_binning:
            local_ncore = 1 if file_workers > 1 else ncore
            image = bin_fn(image, binning, ncore=local_ncore)
        else:
            image = bin_fn(image, binning)

        if dtype is not None:
            image = image.astype(dtype, copy=False)

        tags = None
        file_key_map = None
        extracted_metadata = {}
        if include_tags or metadata_fields:
            tags = get_tiff_tags(file)

        if metadata_fields:
            file_key_map = _infer_tag_key_map(tags, metadata_fields)
            for field, tag_key in file_key_map.items():
                extracted_metadata[field] = np.nan if tag_key is None else _extract_first_float(tags.get(tag_key))

        if group_key_func is not None:
            group_key = group_key_func(file=file, parsed_name=parsed_name, data_dir=data_dir)
        else:
            group_key = _build_grouped_tiff_key(
                file,
                data_dir,
                group_by=group_by,
                include_parent_folder=include_parent_folder,
                parsed_name=parsed_name,
            )

        return {
            "position": i,
            "group_key": group_key,
            "file": file,
            "parsed_name": parsed_name,
            "image": image,
            "tags": tags,
            "file_key_map": file_key_map,
            "extracted_metadata": extracted_metadata,
        }

    grouped_data = {}
    file_iter = list(enumerate(files))
    if file_workers == 1:
        results_iter = map(_process_one, file_iter)
    else:
        executor = ThreadPoolExecutor(max_workers=file_workers)
        results_iter = executor.map(_process_one, file_iter)

    try:
        for result in tqdm(results_iter, total=len(files)):
            file = result["file"]
            parsed_name = result["parsed_name"]
            group_key = result["group_key"]

            if group_key not in grouped_data:
                grouped_data[group_key] = {
                    "group_key": group_key,
                    "scan_name": file.stem if parsed_name is None else parsed_name["scan_name"],
                    "images": [],
                    "files": [],
                    "import_position": [],
                    "uids": [],
                    "image_index": [],
                    "relative_parent": file.parent.relative_to(data_dir).as_posix(),
                }
                if include_tags:
                    grouped_data[group_key]["tif_tags"] = []
                if metadata_fields:
                    grouped_data[group_key]["matched_tag_key_per_file"] = []
                    for field in metadata_fields:
                        grouped_data[group_key][field] = []

            entry = grouped_data[group_key]
            entry["images"].append(result["image"])
            entry["files"].append(file)
            entry["import_position"].append(result["position"])
            entry["uids"].append(None if parsed_name is None else parsed_name["uid"])
            entry["image_index"].append(None if parsed_name is None else parsed_name["image_index"])

            if include_tags:
                entry["tif_tags"].append(result["tags"])
            if metadata_fields:
                entry["matched_tag_key_per_file"].append(result["file_key_map"])
                for field in metadata_fields:
                    entry[field].append(result["extracted_metadata"].get(field, np.nan))
    finally:
        if file_workers != 1:
            executor.shutdown(wait=True)

    for group_key, entry in grouped_data.items():
        sort_order = sorted(
            range(len(entry["files"])),
            key=lambda idx: entry["import_position"][idx],
        )

        entry["images"] = [entry["images"][idx] for idx in sort_order]
        entry["files"] = [entry["files"][idx] for idx in sort_order]
        entry["import_position"] = [entry["import_position"][idx] for idx in sort_order]
        entry["uids"] = [entry["uids"][idx] for idx in sort_order]
        entry["image_index"] = [entry["image_index"][idx] for idx in sort_order]
        entry["unique_uids"] = sorted({uid for uid in entry["uids"] if uid is not None})
        entry["n_images"] = len(entry["files"])

        if include_tags:
            entry["tif_tags"] = [entry["tif_tags"][idx] for idx in sort_order]

        if metadata_fields:
            entry["matched_tag_key_per_file"] = [
                entry["matched_tag_key_per_file"][idx] for idx in sort_order
            ]
            for field in metadata_fields:
                entry[field] = np.asarray([entry[field][idx] for idx in sort_order], dtype=float)

        if stack_images:
            entry["images"] = np.stack(entry["images"], axis=0)

    return grouped_data


def _extract_group_images(image_data, label="image_data"):
    """
    Normalize supported image inputs into a 2D image or 3D stack.
    """
    if isinstance(image_data, dict):
        if "images" in image_data:
            image_data = image_data["images"]
        elif "Image" in image_data:
            image_data = image_data["Image"]
        else:
            raise ValueError(f"{label} dict must contain 'images' or 'Image'")

    if isinstance(image_data, list):
        if len(image_data) == 0:
            raise ValueError(f"{label} image list is empty")
        image_data = np.stack(image_data, axis=0)

    image_array = np.asarray(image_data)
    if image_array.ndim not in (2, 3):
        raise ValueError(f"{label} must be a 2D image, 3D stack, or group dict")
    return image_array


def _combine_radiography_stack(image_data, combine="median"):
    """
    Combine a 3D image stack into a single 2D image.
    """
    image_array = _extract_group_images(image_data)
    if image_array.ndim == 2:
        return image_array

    if callable(combine):
        combined = combine(image_array, axis=0)
    elif combine == "median":
        combined = np.median(image_array, axis=0)
    elif combine == "mean":
        combined = np.mean(image_array, axis=0)
    elif combine == "sum":
        combined = np.sum(image_array, axis=0)
    elif combine == "first":
        combined = image_array[0]
    elif combine == "last":
        combined = image_array[-1]
    else:
        raise ValueError("combine must be 'median', 'mean', 'sum', 'first', 'last', or a callable")

    return np.asarray(combined)


def _apply_gamma_filter(image, size=7, ncore=None, gamma_kwargs=None):
    """
    Apply TomoPy-backed gamma/zinger filtering.
    """
    gamma_kwargs = {} if gamma_kwargs is None else dict(gamma_kwargs)
    if "size" not in gamma_kwargs:
        gamma_kwargs["size"] = size
    if "ncore" not in gamma_kwargs:
        gamma_kwargs["ncore"] = ncore
    return remove_gammas(image, **gamma_kwargs)


def _prepare_radiography_reference(
    reference,
    *,
    reference_name="reference",
    combine="median",
    gamma_filter=False,
    gamma_stage="after_combine",
    gamma_size=7,
    gamma_ncore=None,
    gamma_kwargs=None,
    shift=None,
):
    """
    Prepare white or dark reference data from a single image, stack, or group dict.
    """
    if reference is None:
        return None

    if gamma_stage not in ("before_combine", "after_combine"):
        raise ValueError(f"{reference_name} gamma_stage must be 'before_combine' or 'after_combine'")

    reference_data = _extract_group_images(reference, label=reference_name)
    if gamma_filter and reference_data.ndim == 3 and gamma_stage == "before_combine":
        reference_data = _apply_gamma_filter(
            reference_data,
            size=gamma_size,
            ncore=gamma_ncore,
            gamma_kwargs=gamma_kwargs,
        )

    reference_image = _combine_radiography_stack(reference_data, combine=combine)

    if gamma_filter and gamma_stage == "after_combine":
        reference_image = _apply_gamma_filter(
            reference_image,
            size=gamma_size,
            ncore=gamma_ncore,
            gamma_kwargs=gamma_kwargs,
        )

    reference_image = np.asarray(reference_image, dtype=np.float32)
    if shift is not None:
        reference_image = shift_image(reference_image, shift=shift)

    return reference_image


def process_radiography_groups(
    grouped_data,
    *,
    combine="median",
    gamma_filter=False,
    gamma_stage="after_combine",
    gamma_size=7,
    gamma_ncore=None,
    gamma_kwargs=None,
    white=None,
    dark=None,
    white_combine="median",
    dark_combine="median",
    filter_white=False,
    filter_dark=False,
    white_gamma_stage="after_combine",
    dark_gamma_stage="after_combine",
    white_gamma_kwargs=None,
    dark_gamma_kwargs=None,
    white_shift=None,
    roi_norm_window=None,
    roi_norm_function=None,
    dose_norm_window=None,
    dose_norm_function=None,
    auto_background=False,
    auto_background_kwargs=None,
    return_combined=True,
    return_transmission=False,
    return_attenuation=False,
    minus_log_clip_min=1e-12,
    show_progress=True,
    print_progress=False,
):
    """
    Process grouped radiography exposures into combined, transmission, and/or attenuation images.

    Parameters
    ----------
    grouped_data : dict
        Output of ``import_radiography_tiff_groups`` or a similarly structured dict.
    combine : {"median", "mean", "sum", "first", "last"} or callable, default "median"
        Combination method used for each exposure stack.
    gamma_filter : bool, default False
        If True, apply gamma/zinger filtering to the sample images.
    gamma_stage : {"before_combine", "after_combine"}, default "after_combine"
        Whether gamma filtering is applied to each exposure before combining or
        to the combined image afterward.
    gamma_size : int, default 7
        Median window size used by gamma removal.
    gamma_ncore : int or None, optional
        Number of cores forwarded to gamma filtering when supported.
    gamma_kwargs : dict or None, optional
        Additional keyword arguments forwarded to ``remove_gammas`` for the sample images.
    white, dark : np.ndarray, list, or dict, optional
        White and dark references as a single 2D image, 3D stack, or importer group dict.
        If both are omitted, normalization is skipped.
    white_combine, dark_combine : str or callable, default "median"
        Combination method for white and dark stacks.
    filter_white, filter_dark : bool, default False
        If True, gamma-filter white/dark references.
    white_gamma_stage, dark_gamma_stage : {"before_combine", "after_combine"}
        Gamma-filter stage for white and dark references.
    white_gamma_kwargs, dark_gamma_kwargs : dict or None, optional
        Additional keyword arguments forwarded to ``remove_gammas`` for the
        white and dark references.
    white_shift : tuple[float, float] or None, optional
        Optional ``(dy, dx)`` shift applied to the white image before normalization.
    roi_norm_window : dict or None, optional
        If provided, apply ``normalize_roi`` to the transmission image.
    roi_norm_function : callable or None, optional
        Function passed to ``normalize_roi``.
    dose_norm_window : dict or None, optional
        If provided, apply ``normalize_dose`` using the processed white image.
    dose_norm_function : callable or None, optional
        Function passed to ``normalize_dose``.
    auto_background : bool, default False
        If True, apply ``normalize_auto_background`` after other transmission normalization steps.
    auto_background_kwargs : dict or None, optional
        Keyword arguments forwarded to ``normalize_auto_background``.
    return_combined : bool, default True
        Include the combined image for each group.
    return_transmission : bool, default False
        Include the transmission image for each group.
    return_attenuation : bool, default False
        Include the attenuation image for each group.
    minus_log_clip_min : float or None, default 1e-12
        Lower clip value applied before ``-log`` to avoid invalid values.
    show_progress : bool, default True
        Show a ``tqdm`` progress bar while processing groups.
    print_progress : bool, default False
        Print one-line progress information for each group.

    Returns
    -------
    dict
        Per-group processed images and copied metadata.
    """
    if gamma_stage not in ("before_combine", "after_combine"):
        raise ValueError("gamma_stage must be 'before_combine' or 'after_combine'")

    if not isinstance(grouped_data, dict) or len(grouped_data) == 0:
        raise ValueError("grouped_data must be a non-empty dict from import_radiography_tiff_groups")

    need_transmission = (
        return_transmission
        or return_attenuation
        or roi_norm_window is not None
        or dose_norm_window is not None
        or auto_background
    )

    white_image = _prepare_radiography_reference(
        white,
        reference_name="white",
        combine=white_combine,
        gamma_filter=filter_white,
        gamma_stage=white_gamma_stage,
        gamma_size=gamma_size,
        gamma_ncore=gamma_ncore,
        gamma_kwargs=white_gamma_kwargs if white_gamma_kwargs is not None else gamma_kwargs,
        shift=white_shift,
    )
    dark_image = _prepare_radiography_reference(
        dark,
        reference_name="dark",
        combine=dark_combine,
        gamma_filter=filter_dark,
        gamma_stage=dark_gamma_stage,
        gamma_size=gamma_size,
        gamma_ncore=gamma_ncore,
        gamma_kwargs=dark_gamma_kwargs if dark_gamma_kwargs is not None else gamma_kwargs,
        shift=None,
    )

    if need_transmission and white_image is None:
        raise ValueError(
            "white must be provided when requesting transmission/attenuation output or additional normalization steps"
        )

    if white_image is not None and dark_image is None:
        dark_image = np.zeros_like(white_image, dtype=np.float32)

    if white_image is not None and dark_image is not None and white_image.shape != dark_image.shape:
        raise ValueError(
            f"white and dark must have matching shapes: {white_image.shape} vs {dark_image.shape}"
        )

    auto_background_kwargs = {} if auto_background_kwargs is None else dict(auto_background_kwargs)
    processed = {}
    group_iter = grouped_data.items()
    if show_progress:
        group_iter = tqdm(
            group_iter,
            total=len(grouped_data),
            desc="Processing radiography",
        )

    for group_key, group in group_iter:
        image_stack = _extract_group_images(group, label=f"group '{group_key}'")
        n_input_images = image_stack.shape[0] if image_stack.ndim == 3 else 1

        if gamma_filter and image_stack.ndim == 3 and gamma_stage == "before_combine":
            image_stack = _apply_gamma_filter(
                image_stack,
                size=gamma_size,
                ncore=gamma_ncore,
                gamma_kwargs=gamma_kwargs,
            )

        combined_image = _combine_radiography_stack(image_stack, combine=combine)
        combined_image = np.asarray(combined_image, dtype=np.float32)

        if gamma_filter and gamma_stage == "after_combine":
            combined_image = np.asarray(
                _apply_gamma_filter(
                    combined_image,
                    size=gamma_size,
                    ncore=gamma_ncore,
                    gamma_kwargs=gamma_kwargs,
                ),
                dtype=np.float32,
            )

        entry = {
            "group_key": group_key,
            "scan_name": group.get("scan_name", group_key),
            "files": group.get("files"),
            "uids": group.get("uids"),
            "unique_uids": group.get("unique_uids"),
            "image_index": group.get("image_index"),
            "n_images": group.get("n_images", n_input_images),
            "processing": {
                "combine": combine if not callable(combine) else getattr(combine, "__name__", "callable"),
                "gamma_filter": gamma_filter,
                "gamma_stage": gamma_stage,
                "gamma_size": gamma_size,
                "normalized": bool(need_transmission),
            },
        }

        if "tif_tags" in group:
            entry["tif_tags"] = group["tif_tags"]
        if "matched_tag_key_per_file" in group:
            entry["matched_tag_key_per_file"] = group["matched_tag_key_per_file"]

        for metadata_key, metadata_value in group.items():
            if metadata_key in entry:
                continue
            if metadata_key in {
                "images",
                "Image",
                "group_key",
                "scan_name",
                "files",
                "uids",
                "unique_uids",
                "image_index",
                "n_images",
                "tif_tags",
                "matched_tag_key_per_file",
                "processing",
            }:
                continue
            entry[metadata_key] = metadata_value

        if return_combined:
            entry["combined_image"] = combined_image

        if need_transmission:
            if white_image.shape != combined_image.shape:
                raise ValueError(
                    f"white image shape {white_image.shape} does not match combined group shape {combined_image.shape} for group '{group_key}'"
                )
            if dark_image.shape != combined_image.shape:
                raise ValueError(
                    f"dark image shape {dark_image.shape} does not match combined group shape {combined_image.shape} for group '{group_key}'"
                )

            transmission = normalize(combined_image, white_image, dark_image)

            if dose_norm_window is not None:
                transmission = normalize_dose(
                    transmission,
                    white_image,
                    dose_norm_window,
                    function=dose_norm_function,
                )

            if roi_norm_window is not None:
                transmission = normalize_roi(
                    transmission,
                    roi_window=roi_norm_window,
                    function=roi_norm_function,
                )

            if auto_background:
                transmission = normalize_auto_background(transmission, **auto_background_kwargs)

            transmission = np.asarray(transmission, dtype=np.float32)

            if return_transmission:
                entry["transmission"] = transmission

            if return_attenuation:
                attenuation_input = transmission
                if minus_log_clip_min is not None:
                    attenuation_input = np.clip(attenuation_input, minus_log_clip_min, None)
                entry["attenuation"] = minus_log(attenuation_input)

        processed[group_key] = entry

        if print_progress:
            print(
                f"{group_key}: n_images={group.get('n_images', '?')}, "
                f"combined_shape={combined_image.shape}, normalized={need_transmission}"
            )

    return processed

def epics_timestamp_to_local_datetime(epics_timestamp):
    """
    Convert an EPICS timestamp (seconds since 1990-01-01) to a local datetime object.
    """
    unix_epoch = datetime(1970, 1, 1)
    epics_epoch = datetime(1990, 1, 1)
    offset = (epics_epoch - unix_epoch).total_seconds()
    unix_timestamp = epics_timestamp + offset
    return datetime.fromtimestamp(unix_timestamp)  # Local time

def save_reconstructed_slices(recon, output_dir, base_filename="recon", save_confirm=True, start_index=0):
    """
    Save the reconstructed slices as TIFF files using imageio with a continuous index.

    Parameters:
    recon (numpy.ndarray): The reconstructed volume.
    output_dir (str): Directory to save TIFF files.
    base_filename (str): Base name for each TIFF file.
    save_confirm (bool): Prompt before saving.
    start_index (int): Starting index for file naming (for continuous indexing).
    """
    total_size_gb = recon.nbytes / (1024 ** 3)
    print(f"Total size of the reconstructed volume: {total_size_gb:.2f} GB")

    os.makedirs(output_dir, exist_ok=True)
    example_output_file = os.path.join(output_dir, f'{base_filename}_{start_index:04d}.tif')
    print(f'Example of the full path to the first saved file: {example_output_file}')

    if save_confirm:
        confirm = input(f"Do you want to proceed with saving the reconstructed slices? (y/n): ")
        if confirm.lower() != 'y':
            print("Export canceled.")
            return

    for i in tqdm(range(recon.shape[0]), desc="Saving slices"):
        output_file = os.path.join(output_dir, f'{base_filename}_{start_index + i:04d}.tif')
        imageio.imwrite(output_file, recon[i].astype(np.float32))



def bin_2d_array(arr, bin_size):
    """
    Bins a 2D array by averaging over non-overlapping windows of size (bin_size_x, bin_size_y).
    If the array shape is not divisible by the bin size, it will be cropped from the end.

    Parameters:
        arr (np.ndarray): Input 2D array.
        bin_size (tuple): (bin_size_x, bin_size_y) for rows and columns.

    Returns:
        np.ndarray: The binned 2D array.
    """
    if arr.ndim != 2:
        raise ValueError("Input array must be 2D")

    bin_size_x, bin_size_y = bin_size
    if bin_size_x == 1 and bin_size_y == 1:
        return arr

    m, n = arr.shape

    # Crop the array so that its shape is divisible by the bin sizes
    new_m = m - (m % bin_size_x)
    new_n = n - (n % bin_size_y)
    if new_m != m or new_n != n:
        arr = arr[:new_m, :new_n]

    # Reshape and compute the mean over the binned sections
    return arr.reshape(new_m // bin_size_x, bin_size_x, new_n // bin_size_y, bin_size_y).mean(axis=(1, 3))

_NUMBA_BIN2D_PARALLEL = None
_NUMBA_MODULE = None
_NUMBA_THREADS_SET = None

try:
    import numba as _NUMBA_MODULE
except Exception:
    _NUMBA_MODULE = None

def _get_numba_bin2d_parallel():
    """
    Lazily compile/load the parallel Numba kernel used by bin_2d_array_fast.
    """
    global _NUMBA_BIN2D_PARALLEL
    if _NUMBA_BIN2D_PARALLEL is None:
        if _NUMBA_MODULE is None:
            return None
        njit = _NUMBA_MODULE.njit
        prange = _NUMBA_MODULE.prange

        @njit(cache=False, parallel=True)
        def _bin2d_parallel(arr, bx, by):
            m, n = arr.shape
            new_m = (m // bx) * bx
            new_n = (n // by) * by
            out_m = new_m // bx
            out_n = new_n // by
            out = np.empty((out_m, out_n), dtype=np.float32)
            inv = 1.0 / (bx * by)

            for i in prange(out_m):
                ii = i * bx
                for j in range(out_n):
                    jj = j * by
                    s = 0.0
                    for di in range(bx):
                        for dj in range(by):
                            s += arr[ii + di, jj + dj]
                    out[i, j] = s * inv
            return out

        _NUMBA_BIN2D_PARALLEL = _bin2d_parallel

    return _NUMBA_BIN2D_PARALLEL

def _set_numba_threads_if_needed(ncore):
    """
    Set Numba thread count only when the requested value changes.
    """
    global _NUMBA_THREADS_SET
    if _NUMBA_MODULE is None or ncore is None:
        return
    ncore = int(ncore)
    if ncore < 1:
        raise ValueError("ncore must be >= 1")
    if _NUMBA_THREADS_SET != ncore:
        _NUMBA_MODULE.set_num_threads(ncore)
        _NUMBA_THREADS_SET = ncore

def bin_2d_array_fast(arr, bin_size, ncore=None, out_dtype=np.float32):
    """
    Fast 2D binning with optional multithreading via Numba.
    Falls back to a NumPy implementation if Numba is unavailable.

    Parameters:
        arr (np.ndarray): Input 2D array.
        bin_size (int or tuple): Bin factor as int or (row_bin, col_bin).
        ncore (int or None): Number of CPU threads for Numba path.
            If None, Numba default thread count is used.
        out_dtype (np.dtype): Output/accumulator dtype for NumPy fallback path.

    Returns:
        np.ndarray: Binned 2D array.
    """
    if arr.ndim != 2:
        raise ValueError("Input array must be 2D")

    if isinstance(bin_size, int):
        bx = by = bin_size
    else:
        bx, by = bin_size

    if bx < 1 or by < 1:
        raise ValueError("bin_size values must be >= 1")
    if bx == 1 and by == 1:
        return arr

    m, n = arr.shape
    new_m = (m // bx) * bx
    new_n = (n // by) * by
    if new_m == 0 or new_n == 0:
        raise ValueError("bin_size is larger than array dimensions")

    a = arr[:new_m, :new_n]

    # Fast path: parallel Numba kernel.
    kernel = _get_numba_bin2d_parallel()
    if kernel is not None:
        _set_numba_threads_if_needed(ncore)
        # Keep original dtype/layout to avoid unnecessary copies; Numba handles strided arrays.
        try:
            return kernel(a, bx, by)
        except Exception:
            pass

    # Fallback path: pure NumPy, still fully vectorized.
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    out = a.reshape(new_m // bx, bx, new_n // by, by).sum(axis=(1, 3), dtype=out_dtype)
    out *= 1.0 / (bx * by)
    return out

def dose_normalize_with_roi(projection, whitefield, roi):
    """
    Normalize a projection image to match the mean value of the whitefield within a given ROI.
    
    Args:
        projection (np.ndarray): The projection image to normalize.
        whitefield (np.ndarray): The whitefield (open beam) image.
        roi (tuple): ((row_start, row_end), (col_start, col_end)) defining the region of interest.
    
    Returns:
        np.ndarray: The normalized projection image.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    # Extract ROI
    (r0, r1), (c0, c1) = roi
    proj_roi = projection[r0:r1, c0:c1]
    white_roi = whitefield[r0:r1, c0:c1]

    mean_proj = np.mean(proj_roi)
    mean_white = np.mean(white_roi)

    print(f"Mean in ROI before normalization: projection={mean_proj:.3f}, whitefield={mean_white:.3f}")

    # Normalize projection
    normalized_proj = projection * (mean_white / mean_proj)

    # Plot with ROI
    fig, ax = plt.subplots()
    im = ax.imshow(projection, cmap='viridis')
    rect = Rectangle((c0, r0), c1-c0, r1-r0, linewidth=2, edgecolor='red', facecolor='none')
    ax.add_patch(rect)
    ax.set_title("Projection with ROI")
    plt.colorbar(im, ax=ax)
    plt.show()

    # Print mean after normalization
    mean_proj_after = np.mean(normalized_proj[r0:r1, c0:c1])
    print(f"Mean in ROI after normalization: projection={mean_proj_after:.3f}, whitefield={mean_white:.3f}")

    return normalized_proj

import os
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from tqdm import tqdm

def bin_reconstruction_volume_3d(input_dir, output_dir, binning=(2, 2, 2), file_pattern="*.tif", base_filename="binned"):
    """
    Bin a stack of reconstructed TIFF images in 3D (z, y, x).

    Parameters:
    - input_dir (str or Path): Directory with the original reconstruction TIFF images.
    - output_dir (str or Path): Directory to save the binned TIFF images.
    - binning (tuple): Tuple of integers (z_bin, y_bin, x_bin).
    - file_pattern (str): Pattern to match TIFF files in input_dir.
    - base_filename (str): Base filename used when saving binned TIFF slices.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    file_list = sorted(input_dir.glob(file_pattern))
    total_files = len(file_list)
    z_bin, y_bin, x_bin = binning

    if total_files == 0:
        print(f"No files found in {input_dir} matching pattern '{file_pattern}'.")
        return

    # Read one image to get size and dtype
    sample_image = imageio.imread(file_list[0])
    height, width = sample_image.shape
    dtype = sample_image.dtype
    image_bytes = sample_image.nbytes

    # Crop height and width to binning size
    cropped_height = height - (height % y_bin)
    cropped_width = width - (width % x_bin)
    total_images = total_files
    total_voxels = total_images * cropped_height * cropped_width

    # New sizes
    new_z = total_images // z_bin
    new_y = cropped_height // y_bin
    new_x = cropped_width // x_bin
    new_voxels = new_z * new_y * new_x

    total_input_size_gb = (total_voxels * sample_image.itemsize) / (1024**3)
    total_output_size_gb = (new_voxels * sample_image.itemsize) / (1024**3)

    print(f"\nInput directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Original volume shape: ({total_images}, {height}, {width})")
    print(f"Effective cropped shape: ({total_images}, {cropped_height}, {cropped_width})")
    print(f"Binning factors (z, y, x): {binning}")
    print(f"New volume shape after binning: ({new_z}, {new_y}, {new_x})")
    print(f"Estimated total input size: {total_input_size_gb:.2f} GB")
    print(f"Estimated total output size: {total_output_size_gb:.2f} GB\n")

    confirm = input("Proceed with binning and saving? (y/n): ")
    if confirm.lower() != 'y':
        print("Operation cancelled.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Process in z chunks
    chunk_size = z_bin
    n_chunks = total_files // chunk_size
    output_index = 0

    for chunk_idx in tqdm(range(n_chunks), desc="Binning 3D volume"):
        chunk_files = file_list[chunk_idx * chunk_size:(chunk_idx + 1) * chunk_size]
        stack = np.stack([imageio.imread(f) for f in chunk_files], axis=0)

        # Crop stack to match binning
        stack = stack[:, :cropped_height, :cropped_width]

        # Bin in y and x, average in z
        binned_stack = stack.mean(axis=0).reshape(
            (new_y, y_bin, new_x, x_bin)
        ).mean(axis=(1, 3))

        output_file = output_dir / f"{base_filename}_{output_index:04d}.tif"
        imageio.imwrite(output_file, binned_stack.astype(dtype))
        output_index += 1

    print(f"\nBinning complete. {output_index} files saved to {output_dir}.")

def remove_gammas(
    image,
    size=6,
    ncore=None,
    dif=-1,
    axis=0,
    symmetric=True,
    preserve_dtype=True,
    verbose=False,
):
    """
    Remove bright and optionally dark gamma/zinger artifacts using TomoPy.

    This function intentionally uses TomoPy's ``remove_outlier`` implementation.
    If ``symmetric`` is True, the same TomoPy filter is applied to ``-image`` to
    suppress dark zingers as well.
    """
    try:
        import tomopy as tp
    except ImportError as exc:
        raise ImportError("remove_gammas requires tomopy to be installed") from exc

    image_array = np.asarray(image)
    original_dtype = image_array.dtype

    if verbose:
        print(f"remove_gammas input:  min={np.min(image_array)}, max={np.max(image_array)}")

    filtered = tp.remove_outlier(
        image_array,
        dif=float(dif),
        size=int(size),
        axis=axis,
        ncore=ncore,
    )

    if verbose:
        print(f"after bright pass:    min={np.min(filtered)}, max={np.max(filtered)}")

    if symmetric:
        filtered = -tp.remove_outlier(
            -filtered,
            dif=float(dif),
            size=int(size),
            axis=axis,
            ncore=ncore,
        )
        if verbose:
            print(f"after dark pass:      min={np.min(filtered)}, max={np.max(filtered)}")

    if not preserve_dtype:
        return filtered

    if np.issubdtype(original_dtype, np.integer):
        info = np.iinfo(original_dtype)
        return np.clip(filtered, info.min, info.max).astype(original_dtype)

    return filtered.astype(original_dtype, copy=False)


import numpy as np
from scipy import fft, ndimage, signal
from skimage.feature import peak_local_max
from dataclasses import dataclass

@dataclass
class FFTdirectoutput:
    # Container to hold the results from the DF calculations
    T: np.ndarray
    V: np.ndarray
    DF: np.ndarray
    DPC: np.ndarray
    fIm: np.ndarray
    fIr: np.ndarray

class DarkFieldProcessor:
    def __init__(self, image, reference, initial_peaks=None, window_size=None, window_type='hanning'):
        self.image = image
        self.reference = reference
        self.window_size = window_size
        self.window_type = window_type  # 'hanning', 'gaussian', or 'box'

        self.fIm = fft.fftshift(fft.fft2(self.image))
        self.fIr = fft.fftshift(fft.fft2(self.reference))
        if initial_peaks is None:
            self.peak_positions = self.find_hex_peaks()
        else:
            self.peak_positions = self.find_peaks(initial_peaks)
        self.output = None

    def find_hex_peaks(self):
        """
        Automatically find the 4 hexagonal spots: center, left, left-up (60 deg), and top-right.
        Returns a list of (row, col) tuples.
        """
        from skimage.feature import peak_local_max
        from scipy.ndimage import gaussian_filter

        fft_abs = np.abs(self.fIr)
        fft_abs_smooth = gaussian_filter(fft_abs, sigma=2)
        center = np.unravel_index(np.argmax(fft_abs), fft_abs.shape)
        peaks = [center]
        y0, x0 = center

        # Find many peaks around the center
        candidate_peaks = peak_local_max(
            fft_abs_smooth, min_distance=20, threshold_rel=0.01, num_peaks=20
        )

        print(f"Candidate peaks: {candidate_peaks}")

        # Remove the center peak if present
        candidate_peaks = [p for p in candidate_peaks if not (p[0] == y0 and p[1] == x0)]
        # Compute angles and distances
        peaks_info = []
        for y, x in candidate_peaks:
            dy = -(y - y0)  # y axis is inverted in images
            dx = x - x0
            angle = np.arctan2(dy, dx)  # radians
            dist = np.hypot(dy, dx)
            peaks_info.append({'pos': (y, x), 'angle': angle, 'dist': dist})

        # Select peaks by angle (hexagonal symmetry: 60° apart)
        def closest_peak(target_angle):
            # Find the peak closest to the target angle and at a reasonable distance
            candidates = [p for p in peaks_info if 0.5 * np.max([pi['dist'] for pi in peaks_info]) < p['dist'] < 1.5 * np.max([pi['dist'] for pi in peaks_info])]
            if not candidates:
                candidates = peaks_info
            return min(candidates, key=lambda p: abs((p['angle'] - target_angle + np.pi) % (2 * np.pi) - np.pi))['pos']

        # Angles in radians: left (π), left-up (2π/3), top-right (π/3)
        left = closest_peak(np.pi)
        left_up = closest_peak(2 * np.pi / 3)
        top_right = closest_peak(np.pi / 3)

        peaks += [left, left_up, top_right]
        return peaks

    def find_peaks(self, initial_peaks):
        refined_peaks = []
        search_radius = 10
        subpixel_window = 5  # window size for subpixel fit
        for guess in initial_peaks:
            r0, c0 = guess
            patch = self.fIr[r0 - search_radius:r0 + search_radius, c0 - search_radius:c0 + search_radius]
            peak_coords = peak_local_max(np.abs(patch), num_peaks=1)
            if peak_coords.size > 0:
                dy, dx = peak_coords[0]
                # Subpixel refinement
                r_peak = r0 - search_radius + dy
                c_peak = c0 - search_radius + dx
                # Extract small patch for subpixel fit
                sub_patch = self.fIr[r_peak - subpixel_window:r_peak + subpixel_window + 1,
                                    c_peak - subpixel_window:c_peak + subpixel_window + 1]
                if sub_patch.shape == (2*subpixel_window+1, 2*subpixel_window+1):
                    sub_dy, sub_dx = subpixel_peak_2d(sub_patch)
                    refined_r = r_peak + sub_dy
                    refined_c = c_peak + sub_dx
                    refined_peaks.append((refined_r, refined_c))
                else:
                    refined_peaks.append((r_peak, c_peak))
            else:
                refined_peaks.append(guess)  # fallback
        return refined_peaks

    def get_window(self, shape):
        if self.window_type == 'hanning':
            return np.outer(np.hanning(shape[0]), np.hanning(shape[1]))
        elif self.window_type == 'gaussian':
            y, x = np.indices(shape)
            cy, cx = shape[0] // 2, shape[1] // 2
            sigma = min(shape) / 3
            return np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))
        else:  # 'box'
            return np.ones(shape)

    def calc_window_size(self):
        dists = []
        for i in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
            dists.append(np.abs(self.peak_positions[i[0]][0] - self.peak_positions[i[1]][0]))
            dists.append(np.abs(self.peak_positions[i[0]][1] - self.peak_positions[i[1]][1]))
        dists = [x for x in dists if x > 25]
        return min(dists) - 3

    def extract_spot(self, F, center):
        if self.window_size is None:
            wsh = self.calc_window_size()
        else:
            wsh = self.window_size
        ratio = self.image.shape[0] / self.image.shape[1]
        wsh0 = int(round(wsh * ratio))
        wsh1 = int(round(wsh))
        r, c = center
        r_int = int(round(r))
        c_int = int(round(c))
        patch = F[r_int - wsh0:r_int + wsh0, c_int - wsh1:c_int + wsh1]
        window = self.get_window(patch.shape)
        return fft.ifft2(patch * window)

    def compute_darkfield(
        self,
        fft_filter=None,  # None, 'threshold', or 'bandpass'
        threshold_percentile=99.5,
        bandpass_radius=40,
        bandpass_sigma=10
    ):
        """
        Compute dark field output, with optional Fourier filtering.
        fft_filter: None, 'threshold', or 'bandpass'
        threshold_percentile: percentile for threshold filter (e.g., 99.5)
        bandpass_radius: radius for bandpass filter (pixels)
        bandpass_sigma: sigma for bandpass filter (pixels)
        """
        fIr = self.fIr.copy()
        fIm = self.fIm.copy()

        # Threshold filter
        if fft_filter == 'threshold':
            abs_fIr = np.abs(fIr)
            abs_fIm = np.abs(fIm)
            thresh_Ir = np.percentile(abs_fIr, threshold_percentile)
            thresh_Im = np.percentile(abs_fIm, threshold_percentile)
            fIr = fIr * (abs_fIr > thresh_Ir)
            fIm = fIm * (abs_fIm > thresh_Im)

        # Bandpass filter
        if fft_filter == 'bandpass':
            def bandpass(F, centers, radius, sigma):
                Y, X = np.indices(F.shape)
                mask = np.zeros(F.shape, dtype=float)
                for cy, cx in centers:
                    r = np.sqrt((Y - cy)**2 + (X - cx)**2)
                    mask += np.exp(-((r - radius)**2) / (2 * sigma**2))
                mask = np.clip(mask, 0, 1)
                return F * mask

            # Use all peak positions except the center for bandpass
            centers = self.peak_positions[1:]
            fIr = bandpass(fIr, centers, bandpass_radius, bandpass_sigma)
            fIm = bandpass(fIm, centers, bandpass_radius, bandpass_sigma)

        cp = self.peak_positions
        Dr0 = self.extract_spot(fIr, cp[0])
        Drs = [self.extract_spot(fIr, cp[i]) for i in [1, 2, 3]]
        Dms = [self.extract_spot(fIm, cp[i]) for i in [1, 2, 3]]
        Dm0 = self.extract_spot(fIm, cp[0])

        T = np.abs(Dm0 / Dr0)
        V = np.stack([np.abs(Dr / Dr0) for Dr in Drs], axis=-1)
        DF = np.stack([np.abs(Dm / Dr0) / v for Dm, Dr, v in zip(Dms, Drs, V.transpose(2, 0, 1))], axis=-1)
        DPC = np.stack([
            -np.arctan2(Dm.imag, Dm.real) + np.arctan2(Dr.imag, Dr.real)
            for Dm, Dr in zip(Dms, Drs)
        ], axis=-1)

        self.output = FFTdirectoutput(T, V, DF, DPC, fIm, fIr)
        return self.output

    def plot_output(self, component='DF', channel=0, **imshow_kwargs):
        if self.output is None:
            raise RuntimeError("You must run compute_darkfield() first.")

        fig, ax = plt.subplots()
        if component == 'DF':
            ax.imshow(self.output.DF[..., channel], cmap='gray', **imshow_kwargs)
            ax.set_title(f"Dark Field Channel {channel}")
        elif component == 'T':
            ax.imshow(self.output.T, cmap='gray', **imshow_kwargs)
            ax.set_title("Transmission")
        elif component == 'V':
            ax.imshow(self.output.V[..., channel], cmap='gray', **imshow_kwargs)
            ax.set_title(f"Visibility Channel {channel}")
        elif component == 'DPC':
            ax.imshow(self.output.DPC[..., channel], cmap='gray', **imshow_kwargs)
            ax.set_title(f"DPC Channel {channel}")
        else:
            raise ValueError(f"Invalid component: {component}. Choose from 'DF', 'T', 'V', 'DPC'.")
        plt.show()

    def show_fft_windows(self):
        from matplotlib.patches import Rectangle, Ellipse

        fig, ax = plt.subplots()
        ax.imshow(np.log(np.abs(self.fIr) + 1), cmap='viridis')

        if self.window_size is None:
            wsh = self.calc_window_size()
        else:
            wsh = self.window_size

        ratio = self.image.shape[0] / self.image.shape[1]
        wsh0 = int(wsh * ratio)
        wsh1 = wsh

        # Draw windows and peak markers
        for r, c in self.peak_positions:
            if self.window_type == 'box':
                patch = Rectangle((c - wsh1, r - wsh0), 2*wsh1, 2*wsh0,
                                linewidth=1.5, edgecolor='red', facecolor='none')
            else:
                patch = Ellipse((c, r), 2*wsh1, 2*wsh0,
                                linewidth=1.5, edgecolor='cyan', facecolor='none')
            ax.add_patch(patch)
            ax.plot(c, r, 'ro')

        # Symmetric zoom around the center to show all six spots
        center_r, center_c = self.peak_positions[0]
        # Compute max distance from center to any peak
        max_dr = max([abs(r - center_r) for r, c in self.peak_positions])
        max_dc = max([abs(c - center_c) for r, c in self.peak_positions])
        margin = int(1.3 * max(wsh0, wsh1))  # Add margin for window size

        half_height = int(np.ceil(max_dr + margin))
        half_width = int(np.ceil(max_dc + margin))

        ax.set_xlim(center_c - half_width, center_c + half_width)
        ax.set_ylim(center_r + half_height, center_r - half_height)  # y axis inverted for images

        ax.set_title("Fourier domain with window overlays")
        plt.show()

import skimage.filters as flt
import scipy.ndimage.filters as flt2

def _spotclean(img,size=5,threshold=0.95):
    fimg=flt2.median_filter(img,size)
    dimg=np.abs(img-fimg)
    
    nbins=256
    h,dx=np.histogram(dimg, bins=nbins, density=True)
    ch=np.cumsum(h)
    ch=ch/np.max(ch)
    th=np.min(dx[np.where(ch>threshold)])
    mask=dimg<th
    
    cimg=mask*img+(1-mask)*fimg
    
    return cimg

def spotclean(img,size=5,threshold=0.95) :
    fimg = []
    if len(img.shape)==2 :
        fimg =  _spotclean(img,size,threshold)
    else :
        fimg = np.zeros(img.shape)
        
        for idx in range(img.shape[0]) :
            fimg[idx]=_spotclean(img[idx],size,threshold)
            
    return fimg


from pathlib import Path
from typing import Dict, Any, Union, Iterable

import numpy as np
import tifffile as tiff
from tifffile.tifffile import TIFF


# Tags that must NOT be copied verbatim
STRUCTURAL_TAGS = {
    "ImageWidth",
    "ImageLength",
    "BitsPerSample",
    "Compression",
    "PhotometricInterpretation",
    "SamplesPerPixel",
    "RowsPerStrip",
    "StripByteCounts",
    "StripOffsets",
    "PlanarConfiguration",
    "SampleFormat",
}


def save_tiff(
    image: np.ndarray,
    filename: Union[str, Path],
    *,
    tif_tags: Dict[str, Any] | None = None,
    create_dir: bool = True,
    overwrite: bool = True,
) -> Path:
    """
    Save a NumPy array as a TIFF file, optionally preserving EPICS areaDetector tags.

    Parameters
    ----------
    image : np.ndarray
        Image data (2D).
    filename : str or Path
        Output file path.
    tif_tags : dict[str, Any], optional
        TIFF tags as returned by `get_tiff_tags`.
    create_dir : bool
        Create parent directory if needed.
    overwrite : bool
        Allow overwriting an existing file.

    Returns
    -------
    Path
        Path to written TIFF.
    """
    filename = Path(filename)

    if filename.suffix.lower() not in {".tif", ".tiff"}:
        filename = filename.with_suffix(".tif")

    if create_dir:
        filename.parent.mkdir(parents=True, exist_ok=True)

    if filename.exists() and not overwrite:
        raise FileExistsError(filename)

    extratags = []

    if tif_tags:
        for name, value in tif_tags.items():
            if name in STRUCTURAL_TAGS:
                continue

            tag = TIFF.TAGS.get(name)

            if tag is None:
                # Unknown/private tag, name may be numeric
                try:
                    code = int(name)
                except ValueError:
                    continue
            
            elif isinstance(tag, int):
                # TIFF.TAGS maps some names directly to integer codes
                code = tag
            
            else:
                # Full TiffTag object
                code = tag.code

            # Infer TIFF dtype
            if isinstance(value, str):
                dtype = "s"
                count = 1
            elif isinstance(value, float):
                dtype = "d"
                count = 1
            elif isinstance(value, int):
                dtype = "i"
                count = 1
            elif isinstance(value, (tuple, list, np.ndarray)):
                count = len(value)
                if all(isinstance(v, int) for v in value):
                    dtype = "i"
                elif all(isinstance(v, float) for v in value):
                    dtype = "d"
                else:
                    continue
            else:
                continue

            extratags.append((code, dtype, count, value, False))

    tiff.imwrite(
        filename,
        image,
        dtype=image.dtype,
        extratags=extratags if extratags else None,
    )

    return filename



import numpy as np
from scipy.ndimage import fourier_shift

def shift_image(
    image: np.ndarray,
    shift: tuple[float, float],
    mode: str = "fourier",
    order: int = 3,
) -> np.ndarray:
    """
    Shift a 2D image by (dy, dx) while preserving dimensions.

    Parameters
    ----------
    image : np.ndarray
        2D image array (H, W).
    shift : tuple[float, float]
        (dy, dx) shift in pixels.
        Positive dy shifts downward.
        Positive dx shifts rightward.
    mode : str
        "fourier"  -> Fourier shift theorem (recommended for subpixel accuracy)
        "spatial"  -> Spline interpolation via scipy.ndimage.shift
    order : int
        Interpolation order (used only for spatial mode).
        0=nearest, 1=linear, 3=cubic (default)

    Returns
    -------
    np.ndarray
        Shifted image with same shape as input.
    """

    if image.ndim != 2:
        raise ValueError("Input must be a 2D array")

    dy, dx = shift

    if mode == "fourier":
        # Fourier shift preserves frequency content
        f = np.fft.fftn(image)
        f_shifted = fourier_shift(f, shift=(dy, dx))
        shifted = np.fft.ifftn(f_shifted).real
        return shifted.astype(image.dtype)

    elif mode == "spatial":
        from scipy.ndimage import shift as spatial_shift
        return spatial_shift(
            image,
            shift=(dy, dx),
            order=order,
            mode="nearest"
        ).astype(image.dtype)

    else:
        raise ValueError("mode must be 'fourier' or 'spatial'")


import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# Fallback shift for preview if you don't pass your own shift_image()
from scipy.ndimage import shift as nd_shift


def _parabolic_subpixel_1d(fm1, f0, fp1, eps=1e-12):
    denom = (fm1 - 2.0*f0 + fp1)
    if abs(denom) < eps:
        return 0.0
    return 0.5*(fm1 - fp1) / denom


def _min_of_smoothed_center(img, yx, half=180, sigma=5.0, subpixel=True, search_radius=None):
    """
    Dark-blob center near yx=(y,x):
      - crop patch
      - Gaussian smooth
      - argmin
      - optional subpixel refinement in x and y using parabolic fit
    Returns:
      (cy, cx) in full-image coords (float),
      patch_raw, patch_smooth,
      (r0, c0) patch origin,
      (iy, ix) integer min index in patch
    """
    y0, x0 = float(yx[0]), float(yx[1])
    H, W = img.shape

    cy0, cx0 = int(round(y0)), int(round(x0))
    r0 = max(0, cy0 - half)
    r1 = min(H, cy0 + half + 1)
    c0 = max(0, cx0 - half)
    c1 = min(W, cx0 + half + 1)

    patch = img[r0:r1, c0:c1].astype(np.float32, copy=False)
    patch_s = gaussian_filter(patch, sigma=sigma)

    if search_radius is None:
        search_mask = np.ones_like(patch_s, dtype=bool)
    else:
        yy, xx = np.ogrid[:patch_s.shape[0], :patch_s.shape[1]]
        seed_y = y0 - r0
        seed_x = x0 - c0
        search_mask = (yy - seed_y)**2 + (xx - seed_x)**2 <= float(search_radius)**2
        if not np.any(search_mask):
            raise ValueError("search_radius excludes the entire search window")

    patch_s_search = np.where(search_mask, patch_s, np.inf)

    iy, ix = np.unravel_index(np.argmin(patch_s_search), patch_s_search.shape)
    y = float(iy)
    x = float(ix)

    if subpixel:
        # x refine
        if 1 <= ix < patch_s.shape[1] - 1 and search_mask[iy, ix-1] and search_mask[iy, ix+1]:
            dx = _parabolic_subpixel_1d(patch_s[iy, ix-1], patch_s[iy, ix], patch_s[iy, ix+1])
        else:
            dx = 0.0
        # y refine
        if 1 <= iy < patch_s.shape[0] - 1 and search_mask[iy-1, ix] and search_mask[iy+1, ix]:
            dy = _parabolic_subpixel_1d(patch_s[iy-1, ix], patch_s[iy, ix], patch_s[iy+1, ix])
        else:
            dy = 0.0

        y += dy
        x += dx

    cy = r0 + y
    cx = c0 + x
    return (cy, cx), patch, patch_s, (r0, c0), (iy, ix)


def _robust_median_shift(shifts):
    shifts = np.asarray(shifts, dtype=float)
    if shifts.size == 0:
        return 0.0, 0.0
    return float(np.median(shifts[:, 0])), float(np.median(shifts[:, 1]))


class InteractiveFlatShiftMinSmoothed:
    """
    Interactive defect-anchored white-field shift estimator (min-of-smoothed method).

    Controls:
      - Left click on Projection panel: add a defect spot
      - Right click on Projection panel: delete nearest spot
      - 'r': reset all spots
      - 'q': quit (disconnect callbacks)

    Output:
      - tool.dy, tool.dx  (shift to apply to WHITE so it matches PROJECTION)
      - printed spot coordinates for reuse in scripted workflows
    """

    def __init__(
        self,
        projection: np.ndarray,
        white: np.ndarray,
        dark: np.ndarray | None = None,
        half: int = 180,
        smooth_sigma: float = 5.0,
        subpixel: bool = True,
        shift_image_fn=None,      # pass your Fourier shift_image(img, (dy,dx))
        eps: float = 1e-6,
        display_percentiles=(1, 99.5),
        print_spot_locations: bool = True,
    ):
        if projection.shape != white.shape:
            raise ValueError(f"projection and white must have same shape: {projection.shape} vs {white.shape}")
        if dark is not None and dark.shape != projection.shape:
            raise ValueError("dark must match projection shape")

        self.P = projection
        self.W = white
        self.D = dark

        self.half = half
        self.smooth_sigma = smooth_sigma
        self.subpixel = subpixel
        self.shift_image_fn = shift_image_fn
        self.eps = eps
        self.display_percentiles = display_percentiles
        self.print_spot_locations = print_spot_locations

        self.clicks = []          # (y,x) click locations
        self.centers_P = []       # refined centers
        self.centers_W = []
        self.shifts = []          # (dy,dx) = Pcenter - Wcenter
        self.dy, self.dx = 0.0, 0.0

        self._setup_figure()
        self._connect()
        self._redraw()

    def get_spot_locations(self):
        """
        Return current spot coordinates for reuse in non-interactive runs.

        Returns
        -------
        dict with keys:
          - clicks_yx
          - centers_projection_yx
          - centers_white_yx
          - shifts_dy_dx
        """
        return {
            "clicks_yx": [tuple(v) for v in self.clicks],
            "centers_projection_yx": [tuple(v) for v in self.centers_P],
            "centers_white_yx": [tuple(v) for v in self.centers_W],
            "shifts_dy_dx": [tuple(v) for v in self.shifts],
        }

    def _print_spot_locations(self):
        if not self.print_spot_locations:
            return
        spots = self.get_spot_locations()
        print("\nSpot locations (copy/paste):")
        print(f"spot_clicks_yx = {spots['clicks_yx']}")
        print(f"spot_centers_projection_yx = {spots['centers_projection_yx']}")
        print(f"spot_centers_white_yx = {spots['centers_white_yx']}")
        print(f"spot_shifts_dy_dx = {spots['shifts_dy_dx']}")
        print(f"white_shift_dy_dx = ({self.dy:.6f}, {self.dx:.6f})")

    def disconnect(self):
        self.fig.canvas.mpl_disconnect(self.cid_click)
        self.fig.canvas.mpl_disconnect(self.cid_key)

    def _setup_figure(self):
        self.fig, self.ax = plt.subplots(1, 4, figsize=(20, 6))
        self.axP, self.axW, self.axN0, self.axN1 = self.ax

        self.axP.set_title("Projection (click dark defects here)")
        self.axW.set_title("White field")
        self.axN0.set_title("Normalized (default)")
        self.axN1.set_title("Normalized (shifted white)")

        for a in self.ax:
            a.axis("off")

        self.imP = self.axP.imshow(self.P, cmap="gray")
        self.imW = self.axW.imshow(self.W, cmap="gray")
        self.imN0 = self.axN0.imshow(np.zeros_like(self.P), cmap="gray")
        self.imN1 = self.axN1.imshow(np.zeros_like(self.P), cmap="gray")

        self.txt = self.fig.text(0.5, 0.02, "", ha="center", va="bottom", fontsize=11)
        self.fig.tight_layout()

    def _connect(self):
        self.cid_click = self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.cid_key = self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _on_key(self, event):
        if event.key == "r":
            self.clicks.clear()
            self.centers_P.clear()
            self.centers_W.clear()
            self.shifts.clear()
            self.dy, self.dx = 0.0, 0.0
            self._print_spot_locations()
            self._redraw()
        elif event.key == "q":
            self.disconnect()
            self.txt.set_text("Disconnected (q).")
            self.fig.canvas.draw_idle()

    def _delete_nearest(self, yx):
        if len(self.clicks) == 0:
            return
        y, x = yx
        d2 = [(cy - y)**2 + (cx - x)**2 for (cy, cx) in self.clicks]
        idx = int(np.argmin(d2))
        for arr in (self.clicks, self.centers_P, self.centers_W, self.shifts):
            arr.pop(idx)
        self._update_shift()

    def _on_click(self, event):
        if event.inaxes != self.axP:
            return
        if event.xdata is None or event.ydata is None:
            return

        y, x = float(event.ydata), float(event.xdata)

        # Right click deletes nearest
        if event.button == 3:
            self._delete_nearest((y, x))
            self._print_spot_locations()
            self._redraw()
            return

        self.clicks.append((y, x))

        # Refine center in BOTH images near same click using min-of-smoothed method
        (yP, xP), _, _, _, _ = _min_of_smoothed_center(
            self.P, (y, x), half=self.half, sigma=self.smooth_sigma, subpixel=self.subpixel
        )
        (yW, xW), _, _, _, _ = _min_of_smoothed_center(
            self.W, (y, x), half=self.half, sigma=self.smooth_sigma, subpixel=self.subpixel
        )

        self.centers_P.append((yP, xP))
        self.centers_W.append((yW, xW))
        self.shifts.append((yP - yW, xP - xW))

        self._update_shift()
        self._print_spot_locations()
        self._redraw()

    def _update_shift(self):
        self.dy, self.dx = _robust_median_shift(self.shifts)

    def _shift_white(self):
        if self.shift_image_fn is not None:
            return self.shift_image_fn(self.W, (self.dy, self.dx))
        # preview fallback
        return nd_shift(self.W, shift=(self.dy, self.dx), order=3, mode="nearest")

    def _normalize(self, P, W):
        if self.D is None:
            return P / np.maximum(W, self.eps)
        return (P - self.D) / np.maximum(W - self.D, self.eps)

    def _set_clim(self, im, data):
        p0, p1 = self.display_percentiles
        vmin, vmax = np.percentile(data, (p0, p1))
        im.set_clim(vmin, vmax)

    def _redraw(self):
        # update display scaling
        self._set_clim(self.imP, self.P)
        self._set_clim(self.imW, self.W)

        N0 = self._normalize(self.P, self.W)
        Wsh = self._shift_white()
        N1 = self._normalize(self.P, Wsh)

        self.imN0.set_data(N0)
        self.imN1.set_data(N1)

        self._set_clim(self.imN0, N0)
        self._set_clim(self.imN1, N1)

        # clear old markers
        for a in (self.axP, self.axW):
            while len(a.lines) > 0:
                a.lines.pop()

        # plot markers: clicks (+) and refined centers (x)
        for (yc, xc), (yP, xP), (yW, xW) in zip(self.clicks, self.centers_P, self.centers_W):
            self.axP.plot([xc], [yc], marker="+", markersize=10, markeredgewidth=2)
            self.axP.plot([xP], [yP], marker="x", markersize=10, markeredgewidth=2)
            self.axW.plot([xW], [yW], marker="x", markersize=10, markeredgewidth=2)

        self.txt.set_text(
            f"Spots: {len(self.clicks)} | shift to apply to WHITE: dy={self.dy:+.3f}px, dx={self.dx:+.3f}px "
            f"| right-click=delete, r=reset, q=quit | method=min(Gaussian σ={self.smooth_sigma})"
        )
        self.fig.canvas.draw_idle()


def FlatShiftMinSmoothedFromCoordinates(
    projection: np.ndarray,
    white: np.ndarray,
    spot_clicks_yx,
    dark: np.ndarray | None = None,
    half: int = 180,
    search_radius: float | None = None,
    smooth_sigma: float = 5.0,
    subpixel: bool = True,
    shift_image_fn=None,   # pass your Fourier shift_image(img, (dy,dx)) if desired
    eps: float = 1e-6,
    display_percentiles=(1, 99.5),
    print_spot_locations: bool = True,
    make_figure: bool = True,
    show_figure: bool = True,
    save_fig: str | Path | None = None,
    dpi: int = 500,
):
    """
    Non-interactive version of InteractiveFlatShiftMinSmoothed.

    Parameters
    ----------
    projection, white : np.ndarray
        Input projection and white-field images (same shape).
    spot_clicks_yx : iterable[(y, x)]
        Seed coordinates for defect locations in projection.
    dark : np.ndarray, optional
        Dark image used in normalization.
    half, smooth_sigma, subpixel : tuning params
        Same min-of-smoothed controls as InteractiveFlatShiftMinSmoothed.
    search_radius : float, optional
        Limit the dark-spot search to within this many pixels of each seed
        coordinate. If omitted, search the full `half` window.
    shift_image_fn : callable, optional
        Function that applies shift to white image using (dy, dx).
    eps : float
        Numerical safety floor for division.
    display_percentiles : tuple(float, float)
        Percentile limits for figure visualization.
    print_spot_locations : bool
        Print copy/paste-ready spot and shift output.
    make_figure : bool
        If True, generate the 4-panel diagnostic figure.
    show_figure : bool
        If True, display the figure.
    save_fig : str or Path, optional
        If provided, save the figure to this path.
    dpi : int
        Figure save DPI.

    Returns
    -------
    tuple(float, float)
        (dy, dx): shift to apply to the white image.
    """
    if projection.shape != white.shape:
        raise ValueError(
            f"projection and white must have same shape: {projection.shape} vs {white.shape}"
        )
    if dark is not None and dark.shape != projection.shape:
        raise ValueError("dark must match projection shape")
    if spot_clicks_yx is None:
        raise ValueError("spot_clicks_yx must be provided (list of (y, x) coordinates)")
    if search_radius is not None and search_radius <= 0:
        raise ValueError("search_radius must be positive")

    clicks = [(float(y), float(x)) for (y, x) in spot_clicks_yx]
    if len(clicks) == 0:
        raise ValueError("spot_clicks_yx must contain at least one (y, x) coordinate")

    centers_P = []
    centers_W = []
    shifts = []

    for y, x in clicks:
        (yP, xP), _, _, _, _ = _min_of_smoothed_center(
            projection,
            (y, x),
            half=half,
            sigma=smooth_sigma,
            subpixel=subpixel,
            search_radius=search_radius,
        )
        (yW, xW), _, _, _, _ = _min_of_smoothed_center(
            white,
            (y, x),
            half=half,
            sigma=smooth_sigma,
            subpixel=subpixel,
            search_radius=search_radius,
        )

        centers_P.append((yP, xP))
        centers_W.append((yW, xW))
        shifts.append((yP - yW, xP - xW))

    dy, dx = _robust_median_shift(shifts)

    if shift_image_fn is not None:
        white_shifted = shift_image_fn(white, (dy, dx))
    else:
        white_shifted = nd_shift(white, shift=(dy, dx), order=3, mode="nearest")

    if dark is None:
        norm_default = projection / np.maximum(white, eps)
        norm_shifted = projection / np.maximum(white_shifted, eps)
    else:
        norm_default = (projection - dark) / np.maximum(white - dark, eps)
        norm_shifted = (projection - dark) / np.maximum(white_shifted - dark, eps)

    fig = None
    axes = None

    if make_figure:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axP, axW = axes[0]
        axN0, axN1 = axes[1]

        axP.set_title("Projection (seeded dark defects)")
        axW.set_title("White field")
        axN0.set_title("Normalized (default)")
        axN1.set_title("Normalized (shifted white)")
        for a in axes.ravel():
            a.axis("off")

        imP = axP.imshow(projection, cmap="gray")
        imW = axW.imshow(white, cmap="gray")
        imN0 = axN0.imshow(norm_default, cmap="gray")
        imN1 = axN1.imshow(norm_shifted, cmap="gray")

        p0, p1 = display_percentiles
        for im, data in (
            (imP, projection),
            (imW, white),
            (imN0, norm_default),
            (imN1, norm_shifted),
        ):
            vmin, vmax = np.percentile(data, (p0, p1))
            im.set_clim(vmin, vmax)

        for (yc, xc), (yP, xP), (yW, xW) in zip(clicks, centers_P, centers_W):
            # Keep seeded click locations visible with "x" markers.
            axP.plot([xc], [yc], marker="x", markersize=8, markeredgewidth=2, color="cyan")
            # Refined centers from min-of-smoothed method (same convention as interactive mode).
            axP.plot([xP], [yP], marker="x", markersize=10, markeredgewidth=2, color="yellow")
            axW.plot([xW], [yW], marker="x", markersize=10, markeredgewidth=2, color="yellow")

        fig.text(
            0.5,
            0.02,
            (
                f"Spots: {len(clicks)} | shift to apply to WHITE: dy={dy:+.3f}px, dx={dx:+.3f}px "
                f"| method=min(Gaussian σ={smooth_sigma})"
            ),
            ha="center",
            va="bottom",
            fontsize=11,
        )
        fig.tight_layout()

        if save_fig is not None:
            save_path = Path(save_fig)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

        if show_figure:
            plt.show()
        else:
            plt.close(fig)

    if print_spot_locations:
        print("\nSpot locations (copy/paste):")
        print(f"spot_clicks_yx = {clicks}")
        print(f"spot_centers_projection_yx = {centers_P}")
        print(f"spot_centers_white_yx = {centers_W}")
        print(f"spot_shifts_dy_dx = {shifts}")
        print(f"white_shift_dy_dx = ({dy:.6f}, {dx:.6f})")

    return dy, dx
