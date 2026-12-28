"""
Render the image of a virtual pinhole camera from a recorded one.

Only the rotation and the intrinsics differ; both cameras are treated as sitting at the
same point, so the parallax from their different positions is ignored. Pixels the
recorded camera did not see stay black.

A camera is a dict like a view in carla_szenarien/rig.json: yaw (left positive), pitch
(down positive), roll (left side up positive) in degrees, fx, fy, cx, cy, width and
height in pixels.
"""
from typing import NamedTuple

import numpy as np


class SamplingMap(NamedTuple):
    """For each target pixel: its position in the source image and whether it lies inside."""

    x: np.ndarray        # (height, width), source column, 0 is the centre of the first pixel
    y: np.ndarray        # (height, width), source row
    valid: np.ndarray    # (height, width), bool


def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """
    Return the matrix that turns camera coordinates into vehicle coordinates.

    Both use x forward, y left, z up. The order is yaw, then pitch, then roll.

    :return: 3x3 rotation matrix
    """
    y, p, r = np.radians([yaw, pitch, roll])
    about_z = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    about_y = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    about_x = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])

    return about_z @ about_y @ about_x


def sampling_map(source: dict, target: dict) -> SamplingMap:
    """
    Compute where each pixel of the target camera is found in the source image.

    :param source: recorded camera
    :param target: virtual camera
    :return: map with the size of the target image
    """
    v, u = np.mgrid[0:target["height"], 0:target["width"]] + 0.5     # pixel centres
    rays = np.stack(
        [np.ones_like(u), -(u - target["cx"]) / target["fx"], -(v - target["cy"]) / target["fy"]], axis=-1,
    )

    # target camera -> vehicle -> source camera (the transpose inverts a rotation)
    to_vehicle = rotation(target["yaw"], target["pitch"], target["roll"])
    to_source = rotation(source["yaw"], source["pitch"], source["roll"]).T
    seen = rays @ (to_source @ to_vehicle).T

    in_front = seen[..., 0] > 1e-6
    depth = np.where(in_front, seen[..., 0], 1.0)
    x = source["cx"] - source["fx"] * seen[..., 1] / depth
    y = source["cy"] - source["fy"] * seen[..., 2] / depth
    valid = in_front & (x >= 0) & (x <= source["width"]) & (y >= 0) & (y <= source["height"])

    return SamplingMap(x - 0.5, y - 0.5, valid)


def remap(images: np.ndarray, mapping: SamplingMap) -> np.ndarray:
    """
    Sample images at the positions of a map with bilinear interpolation.

    :param images: uint8 array (frames, source height, source width, 3)
    :param mapping: result of sampling_map for this source size
    :return: uint8 array (frames, target height, target width, 3)
    """
    height, width = images.shape[1:3]
    x = np.clip(mapping.x, 0, width - 1)
    y = np.clip(mapping.y, 0, height - 1)

    left, top = x.astype(np.int64), y.astype(np.int64)
    right, bottom = np.minimum(left + 1, width - 1), np.minimum(top + 1, height - 1)
    wx = (x - left).astype(np.float32)[..., None]
    wy = (y - top).astype(np.float32)[..., None]

    upper = images[:, top, left] * (1 - wx) + images[:, top, right] * wx
    lower = images[:, bottom, left] * (1 - wx) + images[:, bottom, right] * wx
    out = np.rint(upper * (1 - wy) + lower * wy).astype(np.uint8)
    out[:, ~mapping.valid] = 0

    return out
