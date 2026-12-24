"""Unit tests for dataset.py. Synthetic data only, no access to /bulk.

Run from the project root:  python3 -m pytest
"""
import math
from pathlib import Path

import pytest

from recogdrive_ft.data.dataset import (
    ANCHOR_STRIDE,
    HISTORY_COUNT,
    PREDICTION_COUNT,
    BROKEN_CLIPS,
    build_poses,
    count_samples,
    drop_broken,
    ego_path,
    list_anchors,
    load_ego,
    select_available,
    split_by_group,
    split_key,
    to_ego_frame,
)


def make_row(group_id: str, eligible: bool = True, n_steps: int = 200, origin: str = "div1000_r1") -> dict:
    """Build a minimal index row (all values str, like csv.DictReader gives them)."""
    return {"group_id": group_id, "train_eligible": str(eligible), "n_steps": str(n_steps), "origin": origin}


# --- split_key ---------------------------------------------------------------

@pytest.mark.parametrize("group_id, expected", [
    ("Fahrt_05_v1", "Fahrt_05"),
    ("Fahrt_05", "Fahrt_05"),
    ("div1000:busy|urban|calm", "div1000:busy|urban|calm"),
])
def test_split_key(group_id: str, expected: str) -> None:
    assert split_key({"group_id": group_id}) == expected


# --- select_available --------------------------------------------------------

def test_select_available_drops_origins_without_data() -> None:
    rows = [make_row("a", origin="div1000_r1"), make_row("b", origin="bay_area")]
    assert [r["group_id"] for r in select_available(rows)] == ["a"]


# --- split_by_group ----------------------------------------------------------

@pytest.fixture
def rows() -> list[dict]:
    """20 routes with 3 clips each, one re-recording pair and one ineligible clip."""
    result = [make_row(f"route_{k:02d}") for k in range(20) for _ in range(3)]
    result += [make_row("Fahrt_01"), make_row("Fahrt_01_v1")]
    result.append(make_row("route_00", eligible=False))
    return result


def test_split_keys_are_disjoint(rows: list[dict]) -> None:
    train, val = split_by_group(rows, 0.2, seed=0)
    assert not {split_key(r) for r in train} & {split_key(r) for r in val}


def test_split_keeps_re_recordings_together(rows: list[dict]) -> None:
    for seed in range(10):
        train, _ = split_by_group(rows, 0.2, seed)
        in_train = {r["group_id"] for r in train}
        assert ("Fahrt_01" in in_train) == ("Fahrt_01_v1" in in_train)


def test_split_drops_only_ineligible(rows: list[dict]) -> None:
    train, val = split_by_group(rows, 0.2, seed=0)
    n_eligible = sum(r["train_eligible"] == "True" for r in rows)
    assert len(train) + len(val) == n_eligible
    assert all(r["train_eligible"] == "True" for r in train + val)


def test_split_is_reproducible(rows: list[dict]) -> None:
    assert split_by_group(rows, 0.2, seed=42) == split_by_group(rows, 0.2, seed=42)


def test_split_val_fraction_counts_keys(rows: list[dict]) -> None:
    _, val = split_by_group(rows, 0.2, seed=0)
    assert len({split_key(r) for r in val}) == round(21 * 0.2)   # 21 keys -> 4 val keys


# --- list_anchors / count_samples --------------------------------------------

@pytest.mark.parametrize("n_steps, stride, expected", [
    (120, 5, list(range(15, 76, 5))),          # 13 anchors
    (120, 10, [15, 25, 35, 45, 55, 65, 75]),
    (70, 5, [15, 20, 25]),
    (56, 5, [15]),                             # shortest clip with an anchor
    (55, 5, []),
    (53, 5, []),
])
def test_list_anchors(n_steps: int, stride: int, expected: list[int]) -> None:
    assert list_anchors(n_steps, stride) == expected


def test_count_samples() -> None:
    rows = [make_row("a", n_steps=120), make_row("b", n_steps=55)]
    assert count_samples(rows) == len(list_anchors(120, ANCHOR_STRIDE))


# --- to_ego_frame ------------------------------------------------------------

def test_to_ego_frame_rotated_reference() -> None:
    x, y, _ = to_ego_frame((200, -40, math.pi), (190, -35, 0.0))
    assert math.isclose(x, 10) and math.isclose(y, -5)


def test_to_ego_frame_identity() -> None:
    assert to_ego_frame((5, 7, 1.0), (5, 7, 1.0)) == (0.0, 0.0, 0.0)


def test_to_ego_frame_wraps_yaw() -> None:
    _, _, yaw = to_ego_frame((0, 0, math.radians(-170)), (0, 0, math.radians(170)))
    assert math.isclose(yaw, math.radians(-20))


# --- build_poses -------------------------------------------------------------

def test_build_poses_straight_line() -> None:
    n = 61                                      # t = 20 needs steps up to 20 + 40 = 60
    ego = {"x": [float(i) for i in range(n)], "y": [0.0] * n, "yaw": [0.0] * n}
    assert 20 in list_anchors(n, ANCHOR_STRIDE)

    history, future = build_poses(ego, 20)

    assert len(history) == HISTORY_COUNT and len(future) == PREDICTION_COUNT
    assert history[-1] == (0.0, 0.0, 0.0)       # the reference pose itself
    assert history[0] == (-15.0, 0.0, 0.0)      # 15 steps back, 1 m per step
    assert future[0] == (5.0, 0.0, 0.0)         # 5 steps ahead
    assert future[-1] == (40.0, 0.0, 0.0)


# --- ego_path / load_ego -----------------------------------------------------

def test_ego_path() -> None:
    row = {"clip_dir": "div1000_r1/clip_7", "stem": "scenario_00"}
    assert ego_path(Path("/labels"), row) == Path("/labels/div1000_r1/clip_7/scenario_00_ego.csv")


def test_load_ego_converts_types(tmp_path: Path) -> None:
    path = tmp_path / "x_ego.csv"
    path.write_text(
        "step,t_s,frame,x,y,yaw,speed,accel,yaw_rate\n"
        "0,0.0,1200,1.5,-2.0,0.1,3.0,0.5,0.0\n"
        "1,0.1,1201,1.8,-2.0,0.1,3.1,0.4,0.0\n",
        encoding="utf-8",
    )
    ego = load_ego(path)

    assert ego["step"] == [0, 1] and ego["frame"] == [1200, 1201]
    assert all(isinstance(v, int) for v in ego["frame"])
    assert ego["x"] == [1.5, 1.8] and isinstance(ego["speed"][0], float)


def test_drop_broken_removes_only_the_listed_clips():
    broken = next(iter(BROKEN_CLIPS))
    rows = [{"clip_dir": "a"}, {"clip_dir": broken}, {"clip_dir": "b"}]
    assert drop_broken(rows) == [{"clip_dir": "a"}, {"clip_dir": "b"}]
