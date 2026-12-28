"""
Camera frames of several views and past times for one sample.

Used for models such as AUGUstus that take more than the current front image.
Frames are returned as decoded, resizing and stitching happen elsewhere.
"""
from pathlib import Path

import numpy as np

from recogdrive_ft.data.dataset import HISTORY_COUNT, POSE_SPACING_STEPS, EgoColumns
from recogdrive_ft.data.frames import read_frames, video_path

SURROUND_FRONT = ("front_left", "front", "front_right")


def history_frames(ego: EgoColumns, t: int) -> list[int]:
    """
    Video frame indices of the history poses of step t, oldest first, ending at t.
    """
    history_idx = range(t - (HISTORY_COUNT - 1) * POSE_SPACING_STEPS, t + 1, POSE_SPACING_STEPS)
    return [ego["frame"][i] for i in history_idx]


def read_views(
    video_root: Path, row: dict, frames: list[int], cameras: tuple[str, ...], width: int, height: int,
) -> np.ndarray:
    """
    The same frames from several cameras of one clip.

    :return: uint8 array (cameras, frames, height, width, 3), cameras in the given order
    :raises ValueError: if cameras is empty or a video is too short
    """
    if len(cameras) == 0:
        raise ValueError(f"Cameras {cameras} is empty")
    
    video_paths = [video_path(video_root, row, camera) for camera in cameras]

    views = []
    for path in video_paths:
        views.append(read_frames(path, frames, width, height))

    return np.stack(views)
