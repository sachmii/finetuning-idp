"""Tests for recogdrive_ft.data.reproject and the camera conversion for AUGUstus."""
import numpy as np

from recogdrive_ft.data import augustus_input, reproject

CAMERA = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "fx": 20.0, "fy": 20.0, "cx": 16.0, "cy": 12.0,
          "width": 32, "height": 24}


def noise_images() -> np.ndarray:
    return np.random.default_rng(0).integers(1, 255, (2, 24, 32, 3), np.uint8)


def test_same_camera_returns_the_same_image() -> None:
    images = noise_images()

    out = reproject.remap(images, reproject.sampling_map(CAMERA, CAMERA))

    assert np.array_equal(out, images)


def test_target_turned_left_reads_left_of_the_source_centre() -> None:
    mapping = reproject.sampling_map(CAMERA, CAMERA | {"yaw": 10.0})

    assert mapping.x[12, 16] < 15


def test_target_pitched_down_reads_below_the_source_centre() -> None:
    mapping = reproject.sampling_map(CAMERA, CAMERA | {"pitch": 10.0})

    assert mapping.y[12, 16] > 13


def test_unseen_pixels_are_black() -> None:
    out = reproject.remap(noise_images(), reproject.sampling_map(CAMERA, CAMERA | {"yaw": 180.0}))

    assert not out.any()


def test_augustus_views_have_the_shape_stitch_views_expects() -> None:
    recorded = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "fx": 528.0, "fy": 528.0, "cx": 480.0, "cy": 300.0,
                "width": 960, "height": 600}
    rig = {name: recorded | {"yaw": target["yaw"]} for name, target in augustus_input.CAMERAS.items()}
    views = np.full((3, 1, 600, 960, 3), 7, np.uint8)

    converted = augustus_input.to_augustus_cameras(views, augustus_input.recording_maps(rig))

    assert augustus_input.stitch_views(converted).shape == (1, 512, 2048, 3)
