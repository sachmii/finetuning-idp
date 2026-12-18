"""Split, anchors and pose extraction for the ReCogDrive fine-tuning on CARLA renders.

This module only holds library code. The command-line report lives in
scripts/split_report.py, the tests in tests/test_dataset.py.
"""
import csv
import math
import random
from pathlib import Path

# --- Model format (fixed by the pretrained ReCogDrive planner) ---------------
HISTORY_COUNT = 4          # poses in the history, 0.5 s apart, ending at the anchor
PREDICTION_COUNT = 8       # future poses, 0.5 s apart
POSE_SPACING_STEPS = 5     # 0.5 s at 10 Hz
ANCHOR_STRIDE = 5          # 2 Hz sampling of anchors

# --- Split -------------------------------------------------------------------
VAL_FRACTION = 0.2         # share of split keys (not clips) that go to validation
SPLIT_SEED = 42

# Origins whose videos and labels exist on the ProArt. Bay Area and SimForge rows
# are in labels_index.csv but have no data here, so they must never be used.
AVAILABLE_ORIGINS = frozenset({
    "div1000_r1", "div1000_r2", "div1000_r3", "div1000_r4",
    "yuan_edgar_replay_sft", "yuan_edgar_replay_v1", "yuan_route1_odd",
})

# --- ego.csv -----------------------------------------------------------------
INT_COLUMNS = frozenset({"step", "frame"})   # all other columns are floats

Pose = tuple[float, float, float]            # (x, y, yaw)
EgoColumns = dict[str, list]                 # column name -> values, see load_ego


# --- Index and split ---------------------------------------------------------

def read_index(video_root: Path) -> list[dict]:
    """Read labels_index.csv into a list of dicts (all values are str)."""
    path = video_root / "labels_index.csv"
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def select_available(rows: list[dict]) -> list[dict]:
    """Keep only the rows whose origin has data on this machine (see AVAILABLE_ORIGINS)."""
    return [r for r in rows if r["origin"] in AVAILABLE_ORIGINS]


def split_key(row: dict) -> str:
    """
    Return the key that decides which side of the split a clip belongs to.

    Clips of the same route must share a key, even if their group_id differs.
    Groups named "<name>_v1" are re-recordings of the route "<name>"
    (route overlap measured for Fahrt_02/05/09: 96-97 %), so the "_v1" suffix is removed.
    All other group_ids are returned unchanged.

    :param row: one index row (dict of str)
    :return: the string to split on
    """
    return row["group_id"].removesuffix("_v1")


def split_by_group(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """
    Divide index rows into training and validation rows such that no split key
    (see split_key) appears in both parts.

    Rows with train_eligible != "True" are dropped entirely (they appear in neither
    part). The split is reproducible: same rows and seed give the same result.

    :param rows: list of index rows (dicts of str)
    :param val_fraction: share of the split keys (not clips) that go to validation
    :param seed: seed for shuffling the keys
    :return: (train_rows, val_rows)
    """
    eligible = [r for r in rows if r["train_eligible"] == "True"]
    keys = sorted({split_key(r) for r in eligible})

    rng = random.Random(seed)
    rng.shuffle(keys)

    n_val = max(1, round(len(keys) * val_fraction))
    val_keys = set(keys[:n_val])

    train_rows = [r for r in eligible if split_key(r) not in val_keys]
    val_rows = [r for r in eligible if split_key(r) in val_keys]

    return train_rows, val_rows


# --- Anchors -----------------------------------------------------------------

def list_anchors(n_steps: int, stride: int) -> list[int]:
    """
    Return all step indices t of one clip that can serve as a sample anchor.

    History (HISTORY_COUNT poses) and future (PREDICTION_COUNT poses), each
    POSE_SPACING_STEPS apart, must lie completely inside the clip. Take every
    `stride`-th valid anchor, starting at the first valid one. A too-short clip
    returns an empty list.

    :param n_steps: number of rows in the clip's ego.csv
    :param stride: spacing between anchors in steps
    :return: ascending list of ints
    """
    first_anchor = (HISTORY_COUNT - 1) * POSE_SPACING_STEPS
    last_anchor = (n_steps - 1) - PREDICTION_COUNT * POSE_SPACING_STEPS

    return list(range(first_anchor, last_anchor + 1, stride))


def count_samples(rows: list[dict]) -> int:
    """Return the number of samples (anchors with stride ANCHOR_STRIDE) over all clips in rows."""
    return sum(len(list_anchors(int(r["n_steps"]), ANCHOR_STRIDE)) for r in rows)


# --- Ego labels and poses ----------------------------------------------------

def ego_path(label_root: Path, row: dict) -> Path:
    """
    Return the path of the ego.csv that belongs to one index row.

    The labels live in a separate root with the same clip_dir/stem structure as
    the videos: <label_root>/<clip_dir>/<stem>_ego.csv

    :param label_root: folder carla_szenarien_labels
    :param row: one index row (dict of str)
    :return: path of the ego.csv file
    """
    return label_root / row["clip_dir"] / f"{row['stem']}_ego.csv"


def load_ego(path: Path) -> EgoColumns:
    """
    Read one clip's ego.csv into per-column lists.

    The file has the header step,t_s,frame,x,y,yaw,speed,accel,yaw_rate and one
    row per step, ordered by step. step and frame become ints, every other
    column floats.

    :param path: path to <stem>_ego.csv
    :return: dict mapping column name to the list of converted values
    """
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        cols = {name: [] for name in reader.fieldnames or []}

        for row in reader:
            for name, value in row.items():
                converted = int(value) if name in INT_COLUMNS else float(value)
                cols[name].append(converted)

    return cols


def to_ego_frame(ref: Pose, pose: Pose) -> Pose:
    """
    Convert a pose from the map frame into the frame of a reference pose.

    The new origin is the position of ref, the new x axis is the heading of ref,
    and +y points to the left. Angles are in radians, counter-clockwise from +x
    of the map.

    :param ref: (x, y, yaw) of the reference pose in the map frame
    :param pose: (x, y, yaw) of the pose to convert, in the map frame
    :return: (x, y, yaw) of pose relative to ref, yaw wrapped to [-pi, pi]
    """
    dx, dy = pose[0] - ref[0], pose[1] - ref[1]
    cos_h, sin_h = math.cos(ref[2]), math.sin(ref[2])

    x_ego = cos_h * dx + sin_h * dy
    y_ego = -sin_h * dx + cos_h * dy

    d_yaw = pose[2] - ref[2]
    yaw_ego = math.atan2(math.sin(d_yaw), math.cos(d_yaw))

    return (x_ego, y_ego, yaw_ego)


def pose_at(ego: EgoColumns, i: int) -> Pose:
    """Return the (x, y, yaw) of step i of a clip, in the map frame."""
    return (ego["x"][i], ego["y"][i], ego["yaw"][i])


def build_poses(ego: EgoColumns, t: int) -> tuple[list[Pose], list[Pose]]:
    """
    Cut the history and future poses of one sample out of a clip and express them
    in the frame of the pose at the anchor step t.

    The history has HISTORY_COUNT poses, POSE_SPACING_STEPS apart, ending with
    step t itself. The future has PREDICTION_COUNT poses, starting one spacing
    after t. t must be a valid anchor (see list_anchors).

    :param ego: dict of columns as returned by load_ego
    :param t: anchor step index
    :return: (history, future), each a list of (x, y, yaw) in the frame of pose t,
             history oldest first, future nearest first
    """
    ref = pose_at(ego, t)

    history_idx = range(t - (HISTORY_COUNT - 1) * POSE_SPACING_STEPS, t + 1, POSE_SPACING_STEPS)
    future_idx = range(t + POSE_SPACING_STEPS, t + PREDICTION_COUNT * POSE_SPACING_STEPS + 1, POSE_SPACING_STEPS)

    history = [to_ego_frame(ref, pose_at(ego, i)) for i in history_idx]
    future = [to_ego_frame(ref, pose_at(ego, i)) for i in future_idx]

    return history, future
