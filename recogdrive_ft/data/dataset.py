"""Train/validation split, sample anchors and pose extraction for the CARLA data."""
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

# front video is incomplete (no moov atom), found by job 4994
BROKEN_CLIPS = frozenset({"div1000_r3/scenario_766/ego_8007/sumo_edgar"})

# --- ego.csv -----------------------------------------------------------------
INT_COLUMNS = frozenset({"step", "frame"})   # all other columns are floats

Pose = tuple[float, float, float]            # (x, y, yaw)
EgoColumns = dict[str, list]                 # column name -> values, see load_ego


# --- Index and split ---------------------------------------------------------

def read_index(video_root: Path) -> list[dict]:
    """Read labels_index.csv into a list of rows (all values are str)."""
    path = video_root / "labels_index.csv"
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def select_available(rows: list[dict]) -> list[dict]:
    """Keep only the rows whose origin is listed in AVAILABLE_ORIGINS."""
    return [r for r in rows if r["origin"] in AVAILABLE_ORIGINS]


def drop_broken(rows: list[dict]) -> list[dict]:
    """
    Remove the clips listed in BROKEN_CLIPS.

    Apply it after split_by_group, so that the split stays the same.

    :param rows: index rows
    :return: the rows without the broken clips
    """
    return [r for r in rows if r["clip_dir"] not in BROKEN_CLIPS]


def split_key(row: dict) -> str:
    """
    Return the key that decides on which side of the split a clip belongs.

    Clips of the same route must share a key. A group "<name>_v1" is a re-recording
    of the route "<name>" (96-97 % overlap), so the suffix is removed.

    :param row: one index row
    :return: the group id without a "_v1" suffix
    """
    return row["group_id"].removesuffix("_v1")


def split_by_group(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """
    Split the rows into training and validation so that no split key occurs in both.

    Rows with train_eligible != "True" are dropped. The same rows and seed give the
    same split.

    :param rows: index rows
    :param val_fraction: share of the split keys (not of the clips) used for validation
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
    List all steps t of a clip that can serve as a sample anchor.

    The history and the future of an anchor must lie completely inside the clip.
    Starting at the first such step, every stride-th one is taken.

    :param n_steps: number of rows of the clip's ego.csv
    :param stride: spacing between anchors in steps
    :return: ascending list of anchors, empty if the clip is too short
    """
    first_anchor = (HISTORY_COUNT - 1) * POSE_SPACING_STEPS
    last_anchor = (n_steps - 1) - PREDICTION_COUNT * POSE_SPACING_STEPS

    return list(range(first_anchor, last_anchor + 1, stride))


def count_samples(rows: list[dict]) -> int:
    """Count the samples (anchors with stride ANCHOR_STRIDE) of all clips in rows."""
    return sum(len(list_anchors(int(r["n_steps"]), ANCHOR_STRIDE)) for r in rows)


# --- Ego labels and poses ----------------------------------------------------

def ego_path(label_root: Path, row: dict) -> Path:
    """
    Return the path <label_root>/<clip_dir>/<stem>_ego.csv of one clip.

    :param label_root: folder carla_szenarien_labels
    :param row: one index row
    :return: path of the ego.csv
    """
    return label_root / row["clip_dir"] / f"{row['stem']}_ego.csv"


def load_ego(path: Path) -> EgoColumns:
    """
    Read the ego.csv of one clip into one list per column.

    The columns are step, t_s, frame, x, y, yaw, speed, accel and yaw_rate, with one
    row per step. step and frame are read as int, all others as float.

    :param path: path of the ego.csv
    :return: dict from column name to its values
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
    Express a pose of the map frame relative to a reference pose.

    The new origin is the position of ref, +x points along its heading and +y to the
    left. Angles are in radians, counter-clockwise.

    :param ref: (x, y, yaw) of the reference pose in the map frame
    :param pose: (x, y, yaw) of the pose to convert in the map frame
    :return: (x, y, yaw) relative to ref, yaw in [-pi, pi]
    """
    dx, dy = pose[0] - ref[0], pose[1] - ref[1]
    cos_h, sin_h = math.cos(ref[2]), math.sin(ref[2])

    x_ego = cos_h * dx + sin_h * dy
    y_ego = -sin_h * dx + cos_h * dy

    d_yaw = pose[2] - ref[2]
    yaw_ego = math.atan2(math.sin(d_yaw), math.cos(d_yaw))

    return (x_ego, y_ego, yaw_ego)


def pose_at(ego: EgoColumns, i: int) -> Pose:
    """Return the pose (x, y, yaw) of step i in the map frame."""
    return (ego["x"][i], ego["y"][i], ego["yaw"][i])


def build_poses(ego: EgoColumns, t: int) -> tuple[list[Pose], list[Pose]]:
    """
    Cut the history and future of one sample out of a clip, relative to the pose at t.

    Both are spaced POSE_SPACING_STEPS apart. The history ends with step t itself,
    the future starts one spacing after t. You can assume that t is a valid anchor.

    :param ego: columns as returned by load_ego
    :param t: anchor step
    :return: (history, future) as lists of (x, y, yaw), both in chronological order
    """
    ref = pose_at(ego, t)

    history_idx = range(t - (HISTORY_COUNT - 1) * POSE_SPACING_STEPS, t + 1, POSE_SPACING_STEPS)
    future_idx = range(t + POSE_SPACING_STEPS, t + PREDICTION_COUNT * POSE_SPACING_STEPS + 1, POSE_SPACING_STEPS)

    history = [to_ego_frame(ref, pose_at(ego, i)) for i in history_idx]
    future = [to_ego_frame(ref, pose_at(ego, i)) for i in future_idx]

    return history, future
