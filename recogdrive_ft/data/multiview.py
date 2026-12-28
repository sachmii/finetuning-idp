"""
Camera frames of several views and several past times for one sample.

Preparation for models with more input than the front image at the anchor, e.g.
AUGUstus (front left, front, front right, four times 0.5 s apart). The frames are
returned as decoded; model-specific resizing and stitching is not done here.
"""
from pathlib import Path

import numpy as np

from recogdrive_ft.data.dataset import HISTORY_COUNT, POSE_SPACING_STEPS, EgoColumns
from recogdrive_ft.data.frames import read_frames, video_path

SURROUND_FRONT = ("front_left", "front", "front_right")


def history_frames(ego: EgoColumns, t: int) -> list[int]:
    """
    Return the video frames that belong to the pose history of anchor step t.

    :param ego: columns as returned by load_ego
    :param t: anchor step, must be valid
    :return: HISTORY_COUNT frame indices, oldest first, the last one is the anchor
    """
    history_idx = range(t - (HISTORY_COUNT - 1) * POSE_SPACING_STEPS, t + 1, POSE_SPACING_STEPS)
    return [ego["frame"][i] for i in history_idx]


def read_views(
    video_root: Path, row: dict, frames: list[int], cameras: tuple[str, ...], width: int, height: int,
) -> np.ndarray:
    """
    Decode the same frames from the videos of several cameras of one clip.

    :param video_root: folder carla_szenarien
    :param row: index row of the clip
    :param frames: frame indices, strictly increasing
    :param cameras: camera names as in the file names, e.g. SURROUND_FRONT
    :param width: frame width in pixels
    :param height: frame height in pixels
    :return: uint8 array (cameras, frames, height, width, 3) in the given order
    :raises ValueError: if cameras is empty or a video does not contain the frames
    """
    if len(cameras) == 0:
        raise ValueError(f"Cameras {cameras} is empty")
    
    video_paths = [video_path(video_root, row, camera) for camera in cameras]

    views = []
    for path in video_paths:
        views.append(read_frames(path, frames, width, height))

    return np.stack(views)
