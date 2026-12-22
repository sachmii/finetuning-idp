"""
Read single frames of the CARLA videos with the system ffmpeg.

The index of a frame in the mp4 is the column "frame" of ego.csv.
"""
import subprocess
from pathlib import Path

import numpy as np


def video_path(video_root: Path, row: dict, camera: str) -> Path:
    """
    Return the path <video_root>/<clip_dir>/<stem>_<camera>.mp4 of one video.

    :param video_root: folder carla_szenarien
    :param row: one index row
    :param camera: camera name, e.g. "front"
    :return: path of the mp4
    """
    return video_root / row["clip_dir"] / f"{row['stem']}_{camera}.mp4"


def select_expression(indices: list[int]) -> str:
    r"""
    Build the ffmpeg select expression that keeps exactly the given frames.

    For [15, 20] it is "eq(n\,15)+eq(n\,20)". ffmpeg returns frames in video order,
    so the indices must be strictly increasing.

    :param indices: 0-based frame indices
    :return: the expression
    :raises ValueError: if indices is empty or not strictly increasing
    """
    if not indices:
        raise ValueError("indices must not be empty")
    if any(b <= a for a, b in zip(indices, indices[1:])):
        raise ValueError(f"indices must be strictly increasing, got {indices}")
    return "+".join(f"eq(n\\,{i})" for i in indices)


def read_frames(video: Path, indices: list[int], width: int, height: int) -> np.ndarray:
    """
    Decode the given frames of one video into an RGB array.

    :param video: path of the mp4
    :param indices: 0-based frame indices, strictly increasing
    :param width: frame width in pixels
    :param height: frame height in pixels
    :return: uint8 array (len(indices), height, width, 3)
    :raises ValueError: if the indices are invalid or the video is too short
    """
    expression = select_expression(indices)
    command = [
        "ffmpeg", "-v", "error",
        "-i", str(video),
        "-vf", f"select='{expression}'",
        "-vsync", "0",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-",
    ]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
    if len(frames) != len(indices):
        raise ValueError(
            f"{video} gave {len(frames)} frames, requested {len(indices)}: {indices}"
        )
    return frames
