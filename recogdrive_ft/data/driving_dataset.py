"""The training samples without images: one sample is one anchor step of one clip."""
from pathlib import Path
from typing import Any

from recogdrive_ft.data.dataset import (
    ANCHOR_STRIDE,
    build_poses,
    ego_path,
    list_anchors,
    load_ego,
)
from recogdrive_ft.data.features import LATERAL_THRESHOLD_M, build_status_feature, derive_command
from recogdrive_ft.data.target_range import out_of_range


def build_sample_index(rows: list[dict], stride: int) -> list[tuple[int, int]]:
    """
    List every sample of the given clips as a pair (row index, anchor step).

    The pairs are ordered by row index, then by anchor. Clips without a valid anchor
    contribute nothing.

    :param rows: index rows, the column n_steps gives the clip length
    :param stride: spacing between anchors in steps
    :return: list of (position in rows, t)
    """
    result = []

    for i, row in enumerate(rows):
        anchors = list_anchors(int(row["n_steps"]), stride)

        for t in anchors:
            result.append((i, t))

    return result


class DrivingDataset:
    """
    Map-style dataset over all samples of the given clips.

    Only the (row index, anchor) pairs are kept in memory. The ego.csv of a clip is
    read when one of its samples is requested.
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
        """Return the number of samples."""
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, Any]:
        """
        Build sample number i.

        :param i: sample number, 0 <= i < len(self)
        :return: dict with "stem", anchor step "t", video frame index "frame", "history"
                 (4 poses), "future" (8 poses), "command", "status" (STATUS_DIM floats) and
                 "future_out_of_range" (8 bools, True where that waypoint is outside the
                 planner's range)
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
