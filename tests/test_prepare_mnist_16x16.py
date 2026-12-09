"""P2-T01 checks: area-averaging operator, IDX parsing, and the generated 16x16 arrays (when present)."""
import gzip
import struct

import numpy as np
import pytest

from train.prepare_mnist_16x16 import (
    OUTPUT_DIRECTORY,
    build_area_averaging_matrix,
    downsample_images_area_average,
    read_idx_gzip_images,
    read_idx_gzip_labels,
)

# Published MNIST class counts (train: 60000 images, test: 10000 images).
EXPECTED_TRAIN_LABEL_COUNTS = [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949]
EXPECTED_TEST_LABEL_COUNTS = [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]


def test_averaging_matrix_rows_sum_to_one():
    matrix = build_area_averaging_matrix()
    assert matrix.shape == (16, 28)
    np.testing.assert_allclose(matrix.sum(axis=1), np.ones(16))


def test_constant_image_stays_constant_after_downsampling():
    images = np.full((2, 28, 28), 200, dtype=np.uint8)
    downsampled = downsample_images_area_average(images)
    assert downsampled.shape == (2, 16, 16) and downsampled.dtype == np.uint8
    assert np.all(downsampled == 200)


def test_block_of_ones_in_top_left_corner_lands_in_first_output_cells():
    images = np.zeros((1, 28, 28), dtype=np.uint8)
    images[0, :14, :14] = 255
    downsampled = downsample_images_area_average(images)[0]
    assert downsampled[0, 0] == 255  # output cell 0 covers input 0..1.75, fully inside the bright block
    assert downsampled[15, 15] == 0


def test_wrong_shape_is_rejected():
    with pytest.raises(ValueError, match="28, 28"):
        downsample_images_area_average(np.zeros((1, 14, 14), dtype=np.uint8))


def test_idx_parsers_round_trip_a_tiny_file(tmp_path):
    images_path = tmp_path / "images.gz"
    labels_path = tmp_path / "labels.gz"
    pixels = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    with gzip.open(images_path, "wb") as file:
        file.write(struct.pack(">IIII", 2051, 2, 3, 4) + pixels.tobytes())
    with gzip.open(labels_path, "wb") as file:
        file.write(struct.pack(">II", 2049, 2) + bytes([7, 3]))
    np.testing.assert_array_equal(read_idx_gzip_images(images_path), pixels)
    assert read_idx_gzip_labels(labels_path).tolist() == [7, 3]


def test_idx_parser_rejects_wrong_magic(tmp_path):
    path = tmp_path / "bad.gz"
    with gzip.open(path, "wb") as file:
        file.write(struct.pack(">II", 1234, 1) + bytes([0]))
    with pytest.raises(ValueError, match="magic"):
        read_idx_gzip_labels(path)


@pytest.mark.parametrize(
    "split, expected_count, expected_labels",
    [("train", 60000, EXPECTED_TRAIN_LABEL_COUNTS), ("test", 10000, EXPECTED_TEST_LABEL_COUNTS)],
)
def test_generated_arrays_have_expected_shape_dtype_and_label_histogram(split, expected_count, expected_labels):
    images_path = OUTPUT_DIRECTORY / f"{split}_images.npy"
    labels_path = OUTPUT_DIRECTORY / f"{split}_labels.npy"
    if not (images_path.is_file() and labels_path.is_file()):
        pytest.skip("run train/prepare_mnist_16x16.py first (needs datasets/mnist_raw)")
    images = np.load(images_path)
    labels = np.load(labels_path)
    assert images.shape == (expected_count, 16, 16) and images.dtype == np.uint8
    assert labels.shape == (expected_count,) and labels.dtype == np.uint8
    assert np.bincount(labels, minlength=10).tolist() == expected_labels
