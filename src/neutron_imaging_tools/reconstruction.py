"""Tomography and reconstruction-oriented helpers."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from tqdm import tqdm

from .io import save_reconstructed_slices


def bin_reconstruction_volume_3d(input_dir, output_dir, binning=(2, 2, 2), file_pattern="*.tif", base_filename="binned"):
    """
    Bin a stack of reconstructed TIFF images in 3D (z, y, x).

    Parameters
    ----------
    input_dir : str or Path
        Directory containing the original reconstruction TIFF images.
    output_dir : str or Path
        Directory where binned TIFF images will be written.
    binning : tuple[int, int, int]
        Binning factors as ``(z_bin, y_bin, x_bin)``.
    file_pattern : str
        Glob pattern used to select input TIFF files.
    base_filename : str
        Base filename used when saving binned TIFF slices.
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


__all__ = ["bin_reconstruction_volume_3d", "save_reconstructed_slices"]
