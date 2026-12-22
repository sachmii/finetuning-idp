"""Unit tests for target_range.py. Synthetic data only.

Expected values are computed by hand, not with the code under test.
"""
import pytest

from recogdrive_ft.data.dataset import PREDICTION_COUNT, Pose
from recogdrive_ft.data.target_range import (
    HEADING_MAX,
    HEADING_MIN,
    X_MAX,
    X_MIN,
    Y_MAX,
    Y_MIN,
    out_of_range,
    out_of_range_channels,
)


def make_future(**override: float) -> list[Pose]:
    """Build PREDICTION_COUNT poses inside the range; override x, y or heading of the LAST pose."""
    poses = [(5.0 * (i + 1), 0.0, 0.0) for i in range(PREDICTION_COUNT)]
    x, y, heading = poses[-1]
    poses[-1] = (override.get("x", x), override.get("y", y), override.get("heading", heading))
    return poses


def test_bounds_match_the_planner_formulas() -> None:
    # min = -a, max = -a + s for 2 * (v + a) / s - 1 (see recogdrive_diffusion_planner.py:892-894)
    assert (X_MIN, X_MAX) == pytest.approx((-1.57, 65.17))
    assert (Y_MIN, Y_MAX) == pytest.approx((-19.68, 22.32))
    assert (HEADING_MIN, HEADING_MAX) == pytest.approx((-1.67, 1.86))


def test_path_inside_the_range() -> None:
    assert out_of_range(make_future()) is False


@pytest.mark.parametrize("override", [
    {"x": 70.0},                  # 70 m ahead; 17.5 m/s for 4 s
    {"x": 106.3},                 # real straight sample at 26.6 m/s
    {"x": -2.0},                  # behind the anchor
    {"y": 25.0},
    {"y": -20.0},
    {"heading": 2.0},
    {"heading": -1.7},
])
def test_path_outside_the_range(override: dict[str, float]) -> None:
    assert out_of_range(make_future(**override)) is True


@pytest.mark.parametrize("override", [
    {"x": X_MAX}, {"x": X_MIN},
    {"y": Y_MAX}, {"y": Y_MIN},
    {"heading": HEADING_MAX}, {"heading": HEADING_MIN},
])
def test_value_exactly_on_a_bound_is_inside(override: dict[str, float]) -> None:
    assert out_of_range(make_future(**override)) is False


@pytest.mark.parametrize("override", [
    {"x": X_MAX + 0.01}, {"x": X_MIN - 0.01},
    {"y": Y_MAX + 0.01}, {"y": Y_MIN - 0.01},
    {"heading": HEADING_MAX + 0.01}, {"heading": HEADING_MIN - 0.01},
])
def test_value_just_beyond_a_bound_is_outside(override: dict[str, float]) -> None:
    assert out_of_range(make_future(**override)) is True


def test_one_pose_in_the_middle_is_enough() -> None:
    future = make_future()
    future[3] = (20.0, 30.0, 0.0)             # y = 30 m at 2 s, later poses back inside
    assert out_of_range(future) is True


# --- out_of_range_channels ---------------------------------------------------

def test_channels_empty_for_a_path_inside() -> None:
    assert out_of_range_channels(make_future()) == set()


@pytest.mark.parametrize("override, expected", [
    ({"x": 70.0}, {"x"}),
    ({"y": -25.0}, {"y"}),
    ({"heading": 2.5}, {"heading"}),
    ({"x": 70.0, "y": 30.0, "heading": 3.0}, {"x", "y", "heading"}),
    ({"x": X_MAX, "y": Y_MIN, "heading": HEADING_MAX}, set()),      # exactly on the bounds
])
def test_channels_names_the_violated_ones(override: dict[str, float], expected: set[str]) -> None:
    assert out_of_range_channels(make_future(**override)) == expected


def test_channels_collects_over_different_poses() -> None:
    future = make_future()
    future[1] = (10.0, 30.0, 0.0)             # y out of range at 1.0 s
    future[5] = (30.0, 0.0, 2.5)              # heading out of range at 3.0 s
    assert out_of_range_channels(future) == {"y", "heading"}


@pytest.mark.parametrize("override", [{}, {"x": 70.0}, {"y": 25.0}, {"heading": -2.0}])
def test_channels_agree_with_out_of_range(override: dict[str, float]) -> None:
    future = make_future(**override)
    assert out_of_range(future) == bool(out_of_range_channels(future))
