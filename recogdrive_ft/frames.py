"""Read single frames of the CARLA videos.

ReCogDrive looks at one image per sample: the front camera at the anchor step t.
The index of that frame in the mp4 is the `frame` column of ego.csv (see dataset.py).
Videos are decoded with the system ffmpeg: it is installed, opencv/decord/av are not.
"""
import subprocess
from pathlib import Path

import numpy as np


def video_path(video_root: Path, row: dict, camera: str) -> Path:
    """
    Return the path of one camera video that belongs to an index row.

    The videos live in <video_root>/<clip_dir>/<stem>_<camera>.mp4

    :param video_root: folder carla_szenarien
    :param row: one index row (dict of str)
    :param camera: camera name, e.g. "front" or "front_left"
    :return: path of the mp4 file
    """
    return video_root / row["clip_dir"] / f"{row['stem']}_{camera}.mp4"


def select_expression(indices: list[int]) -> str:
    """
    Build the ffmpeg select expression that keeps exactly the frames with these indices.

    The expression is "eq(n\\,15)+eq(n\\,20)" for [15, 20]: n is the 0-based frame
    number, "\\," is ffmpeg's escaped comma, "+" means "or". ffmpeg returns the
    kept frames in video order, so the indices must be strictly increasing,
    otherwise the caller would get frames in a different order than requested.

    :param indices: 0-based frame indices, strictly increasing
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
    Decode the frames with the given indices of one video into an RGB array.

    Runs ffmpeg once, with the filter select='<expression>', and reads the raw
    RGB bytes (3 bytes per pixel) from its output.

    :param video: path of the mp4 file
    :param indices: 0-based frame indices, strictly increasing
    :param width: frame width in pixels (960 for our videos)
    :param height: frame height in pixels (600 for our videos)
    :return: uint8 array of shape (len(indices), height, width, 3)
    :raises ValueError: if the indices are invalid or the video has fewer frames than requested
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
