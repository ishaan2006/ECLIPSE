"""P2-T01: MNIST 28x28 -> 16x16 uint8 by area averaging. Writes datasets/mnist16/*.npy (gitignored).

Input: the four original IDX gzip files in datasets/mnist_raw/ (from ossci-datasets.s3.amazonaws.com/mnist/).
Each output pixel is the average of the input pixels its area covers, with fractional weights at the edges
(28 is not a multiple of 16). The 16x28 averaging matrix is built once; the image is M @ image @ M.T.
Output images are uint8 with shape [number_of_images, 16, 16], rounded to nearest and clipped to 0..255.
"""

import gzip
import struct
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
RAW_DIRECTORY = REPOSITORY_ROOT / "datasets/mnist_raw"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "datasets/mnist16"
INPUT_SIDE_PIXELS = 28
OUTPUT_SIDE_PIXELS = 16


def read_idx_gzip_images(path):
    """Return uint8 array [number_of_images, rows, columns] from an IDX3 gzip file."""
    with gzip.open(path, "rb") as idx_file:
        magic_number, number_of_images, rows, columns = struct.unpack(">IIII", idx_file.read(16))
        if magic_number != 2051:
            raise ValueError(f"{path}: expected IDX3 magic 2051, got {magic_number}")
        pixels = np.frombuffer(idx_file.read(), dtype=np.uint8)
    if pixels.size != number_of_images * rows * columns:
        raise ValueError(f"{path}: pixel count {pixels.size} does not match header")
    return pixels.reshape(number_of_images, rows, columns)


def read_idx_gzip_labels(path):
    """Return uint8 array [number_of_labels] from an IDX1 gzip file."""
    with gzip.open(path, "rb") as idx_file:
        magic_number, number_of_labels = struct.unpack(">II", idx_file.read(8))
        if magic_number != 2049:
            raise ValueError(f"{path}: expected IDX1 magic 2049, got {magic_number}")
        labels = np.frombuffer(idx_file.read(), dtype=np.uint8)
    if labels.size != number_of_labels:
        raise ValueError(f"{path}: label count {labels.size} does not match header")
    return labels


def build_area_averaging_matrix(input_size=INPUT_SIDE_PIXELS, output_size=OUTPUT_SIDE_PIXELS):
    """Matrix [output_size, input_size]; row r holds the overlap of output cell r with each input cell."""
    matrix = np.zeros((output_size, input_size), dtype=np.float64)
    cell_width = input_size / output_size
    for output_index in range(output_size):
        start = output_index * cell_width
        end = start + cell_width
        for input_index in range(int(np.floor(start)), int(np.ceil(end))):
            overlap = min(end, input_index + 1) - max(start, input_index)
            if overlap > 0:
                matrix[output_index, input_index] = overlap
    matrix /= cell_width  # each row then sums to 1 (a weighted average)
    return matrix


def downsample_images_area_average(images_uint8):
    """images_uint8: [number_of_images, 28, 28] -> uint8 [number_of_images, 16, 16]."""
    if images_uint8.ndim != 3 or images_uint8.shape[1:] != (INPUT_SIDE_PIXELS, INPUT_SIDE_PIXELS):
        raise ValueError(f"expected [N, 28, 28] images, got shape {images_uint8.shape}")
    averaging = build_area_averaging_matrix()
    as_float = images_uint8.astype(np.float64)
    downsampled = np.einsum("ri,nij,cj->nrc", averaging, as_float, averaging)
    return np.clip(np.rint(downsampled), 0, 255).astype(np.uint8)


def prepare_split(images_path, labels_path, output_name_prefix):
    images = read_idx_gzip_images(images_path)
    labels = read_idx_gzip_labels(labels_path)
    if images.shape[0] != labels.shape[0]:
        raise ValueError(f"{output_name_prefix}: {images.shape[0]} images but {labels.shape[0]} labels")
    np.save(OUTPUT_DIRECTORY / f"{output_name_prefix}_images.npy", downsample_images_area_average(images))
    np.save(OUTPUT_DIRECTORY / f"{output_name_prefix}_labels.npy", labels)


def main():
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    prepare_split(RAW_DIRECTORY / "train-images-idx3-ubyte.gz", RAW_DIRECTORY / "train-labels-idx1-ubyte.gz", "train")
    prepare_split(RAW_DIRECTORY / "t10k-images-idx3-ubyte.gz", RAW_DIRECTORY / "t10k-labels-idx1-ubyte.gz", "test")


if __name__ == "__main__":
    main()
