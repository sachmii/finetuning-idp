"""
Image input of AUGUstus: three front views stitched into one wide picture per time step.

The crop windows are those of the closed-loop adapter of the evaluation framework
(camera_crop, mode "navsim_simulator_hypothesis"). They expect 960x560 images taken
with the NAVSIM-like cameras, not the raw videos of carla_szenarien.
"""
import numpy as np

CAMERA_WIDTH, CAMERA_HEIGHT = 960, 560
FRONT_ROWS = slice(0, 512)       # front: full width, bottom rows removed
SIDE_ROWS = slice(14, 526)       # left and right: same height as the front
SIDE_COLUMNS = slice(208, 752)   # left and right: centre part, 544 px wide


def stitch_views(views: np.ndarray) -> np.ndarray:
    """
    Crop the three views and put them side by side: left, front, right.

    :param views: uint8 array (3, frames, CAMERA_HEIGHT, CAMERA_WIDTH, 3), cameras
        in the order of multiview.SURROUND_FRONT
    :return: uint8 array (frames, 512, 2048, 3)
    :raises ValueError: if views does not have three cameras of the expected size
    """
    raise NotImplementedError  # TODO
