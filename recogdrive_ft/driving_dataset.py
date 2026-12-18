"""The training samples: one sample = one anchor step t of one clip.

A sample bundles everything the planner needs except the image features
(those come from the cache, keyed by stem and t): history, future target,
command and status vector, plus a per-waypoint flag for targets outside the
planner's range (see target_range.py).
"""
from pathlib import Path
from typing import Any

from recogdrive_ft.dataset import (
    ANCHOR_STRIDE,
    build_poses,
    ego_path,
    list_anchors,
    load_ego,
)
from recogdrive_ft.features import LATERAL_THRESHOLD_M, build_status_feature, derive_command
from recogdrive_ft.target_range import out_of_range


def build_sample_index(rows: list[dict], stride: int) -> list[tuple[int, int]]:
    """
    List every sample of a set of clips as a pair (row index, anchor step).

    The pairs are ordered by row index first, then by anchor step. The number of
    steps of a clip is the `n_steps` column of its index row (a str). Clips
    without any valid anchor contribute nothing.

    :param rows: index rows (dicts of str), e.g. the train split
    :param stride: spacing between anchors in steps
    :return: list of (position of the row in `rows`, t)
    """
    result = []

    for i, row in enumerate(rows):
        anchors = list_anchors(int(row["n_steps"]), stride)

        for t in anchors:
            result.append((i, t))

    return result


class DrivingDataset:
    """
    Map-style dataset: len(ds) samples, ds[i] is the sample with number i.

    Only the (row index, t) pairs are kept in memory; the ego.csv of a clip is
    read when a sample of it is requested (about 1 ms per file).
    """

    def __init__(self, rows: list[dict], label_root: Path, stride: int = ANCHOR_STRIDE) -> None:
        """
        :param rows: index rows of the clips to use
        :param label_root: folder carla_szenarien_labels
        :param stride: spacing between anchors in steps
        """
        self.rows = rows
        self.label_root = label_root
        self.stride = stride
        self.indices = build_sample_index(rows, stride)

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, Any]:
        """
        Build sample number i.

        The returned dict has the keys
          "stem": str, stem of the clip
          "t": int, anchor step
          "frame": int, index of the front-camera frame in the mp4 (the `frame` column at t)
          "history": list of 4 poses (x, y, yaw), oldest first
          "future": list of 8 poses (x, y, yaw), nearest first
          "command": int (see features.py)
          "status": list of STATUS_DIM floats
          "future_out_of_range": list of 8 bools, True where that single waypoint
              lies outside the planner's range

        :param i: sample number, 0 <= i < len(self)
        :return: the sample dict
        :raises IndexError: if i is outside the dataset
        """
        row_index, t = self.indices[i]
        row = self.rows[row_index]

        path = ego_path(self.label_root, row)
        ego_columns = load_ego(path)

        history_poses, future_poses = build_poses(ego_columns, t)
        command = derive_command(future_poses, LATERAL_THRESHOLD_M)

        status_feature = build_status_feature(ego_columns, t, command)

        range_check = [out_of_range([pose]) for pose in future_poses]

        return {
            "stem": row["stem"],
            "t": t,
            "frame": ego_columns["frame"][t],
            "history": history_poses,
            "future": future_poses,
            "command": command,
            "status": status_feature,
            "future_out_of_range": range_check
        }
