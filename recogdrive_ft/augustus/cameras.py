"""
Image input of AUGUstus: three front views stitched into one wide picture per time step.

The crop windows are those of the closed-loop adapter of the evaluation framework
(camera_crop, mode "navsim_simulator_hypothesis"). They expect 960x560 images taken
with the NAVSIM-like cameras, not the raw videos of carla_szenarien.

Recordings of other cameras are first converted with to_augustus_cameras.
"""
import numpy as np

from recogdrive_ft.augustus.multiview import SURROUND_FRONT
from recogdrive_ft.augustus.reproject import SamplingMap, remap, sampling_map

CAMERA_WIDTH, CAMERA_HEIGHT = 960, 560
CAMERA_FOCAL = CAMERA_WIDTH / 2 / np.tan(np.radians(63.71026476489851) / 2)   # horizontal FOV


def camera(yaw: float, pitch: float, roll: float) -> dict:
    """
    One AUGUstus camera as a dict for reproject.
    """
    return {
        "yaw": yaw, "pitch": pitch, "roll": roll, "fx": CAMERA_FOCAL, "fy": CAMERA_FOCAL,
        "cx": CAMERA_WIDTH / 2, "cy": CAMERA_HEIGHT / 2, "width": CAMERA_WIDTH, "height": CAMERA_HEIGHT,
    }


# From the framework's camera variant "roof" (vEDGARFrontCameraConfig.yaml). There yaw is
# positive to the right and pitch positive up (CARLA), so both signs are flipped here.
CAMERAS = {
    "front_left": camera(54.86, 0.84, 0.18),
    "front": camera(-0.44, 1.31, -0.42),
    "front_right": camera(-55.55, 0.82, -1.37),
}
FRONT_ROWS = slice(0, 512)       # front: full width, bottom rows removed
SIDE_ROWS = slice(14, 526)       # left and right: same height as the front
SIDE_COLUMNS = slice(208, 752)   # left and right: centre part, 544 px wide


def stitch_views(views: np.ndarray) -> np.ndarray:
    """
    Crop the three views and join them from left to right.

    :param views: uint8 array (3, frames, 560, 960, 3), ordered as SURROUND_FRONT
    :return: uint8 array (frames, 512, 2048, 3)
    :raises ValueError: for a different number of cameras or image size
    """
    if views.ndim != 5 or views.shape[0] != 3 or views.shape[2:] != (CAMERA_HEIGHT, CAMERA_WIDTH, 3):
        raise ValueError(f"views must be (3, frames, {CAMERA_HEIGHT}, {CAMERA_WIDTH}, 3), got {views.shape}")

    left, front, right = views
    cropped = [
        left[:, SIDE_ROWS, SIDE_COLUMNS],
        front[:, FRONT_ROWS],
        right[:, SIDE_ROWS, SIDE_COLUMNS],
    ]
    return np.concatenate(cropped, axis=2)


def recording_maps(rig_views: dict) -> list[SamplingMap]:
    """
    Sampling maps from our recorded cameras to the AUGUstus cameras.

    They only depend on the rig, so one call covers all samples.

    :param rig_views: the "views" of a rig in carla_szenarien/rig.json
    """
    return [sampling_map(rig_views[name], CAMERAS[name]) for name in SURROUND_FRONT]


def to_augustus_cameras(views: np.ndarray, maps: list[SamplingMap]) -> np.ndarray:
    """
    Re-render recorded views (3, frames, height, width, 3) as the AUGUstus cameras
    would see them.
    """
    return np.stack([remap(images, mapping) for images, mapping in zip(views, maps, strict=True)])
