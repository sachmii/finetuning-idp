"""Tests for recogdrive_ft.data.augustus_input."""
import numpy as np
import pytest

from recogdrive_ft.data import augustus_input


def marked_views() -> np.ndarray:
    """Two time steps; every pixel stores (10 * camera + frame, row % 256, column % 256)."""
    views = np.zeros((3, 2, 560, 960, 3), np.uint8)
    rows, columns = np.mgrid[0:560, 0:960]
    for camera in range(3):
        for frame in range(2):
            views[camera, frame, ..., 0] = 10 * camera + frame
            views[camera, frame, ..., 1] = rows % 256
            views[camera, frame, ..., 2] = columns % 256
    return views


def test_output_shape_and_type() -> None:
    stitched = augustus_input.stitch_views(marked_views())

    assert stitched.shape == (2, 512, 2048, 3)
    assert stitched.dtype == np.uint8


def test_order_is_left_front_right_and_time_is_kept() -> None:
    stitched = augustus_input.stitch_views(marked_views())

    assert [int(stitched[1, 0, column, 0]) for column in (0, 544, 1504)] == [1, 11, 21]


def test_crop_windows() -> None:
    stitched = augustus_input.stitch_views(marked_views())

    assert stitched[0, 0, 0].tolist() == [0, 14, 208]                # left, top left corner
    assert stitched[0, 511, 543].tolist() == [0, 525 % 256, 751 % 256]
    assert stitched[0, 0, 544].tolist() == [10, 0, 0]                # front, top left corner
    assert stitched[0, 511, 1503].tolist() == [10, 511 % 256, 959 % 256]


def test_wrong_size_raises() -> None:
    with pytest.raises(ValueError):
        augustus_input.stitch_views(np.zeros((3, 4, 600, 960, 3), np.uint8))
