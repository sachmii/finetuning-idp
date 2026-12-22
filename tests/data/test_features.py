"""Unit tests for features.py. Synthetic data only.

Expected values are computed by hand (see the comments), not with the code under test.
"""
import pytest

from recogdrive_ft.data.dataset import PREDICTION_COUNT, Pose
from recogdrive_ft.data.features import (
    COMMAND_LEFT,
    COMMAND_RIGHT,
    COMMAND_STRAIGHT,
    COMMAND_UNKNOWN,
    ONE_HOT_DIM,
    STATUS_DIM,
    build_status_feature,
    command_one_hot,
    derive_command,
    ego_acceleration,
    ego_velocity,
)

THRESHOLD = 2.0
FILLER = 99.0   # value of every step except the anchor, so reading a wrong step is detected


def make_future(last_y: float, other_y: float = 0.0) -> list[Pose]:
    """Build PREDICTION_COUNT poses; only the last one has y = last_y."""
    poses = [(float(5 * (i + 1)), other_y, 0.0) for i in range(PREDICTION_COUNT)]
    poses[-1] = (40.0, last_y, 0.0)
    return poses


def make_ego(t: int, speed: float, accel: float, yaw_rate: float, n: int = 61) -> dict[str, list]:
    """Build the columns the status functions read; steps other than t hold FILLER."""
    ego = {name: [FILLER] * n for name in ("speed", "accel", "yaw_rate")}
    ego["speed"][t], ego["accel"][t], ego["yaw_rate"][t] = speed, accel, yaw_rate
    return ego


# --- derive_command ----------------------------------------------------------

@pytest.mark.parametrize("last_y, expected", [
    (7.0, COMMAND_LEFT),            # 7 m to the left of the current line
    (-7.0, COMMAND_RIGHT),          # 7 m to the right
    (0.5, COMMAND_STRAIGHT),
    (-0.5, COMMAND_STRAIGHT),
    (0.0, COMMAND_STRAIGHT),
])
def test_derive_command(last_y: float, expected: int) -> None:
    assert derive_command(make_future(last_y), THRESHOLD) == expected


@pytest.mark.parametrize("last_y, expected", [
    (2.0, COMMAND_STRAIGHT),        # exactly on the threshold is not a turn ("more than")
    (-2.0, COMMAND_STRAIGHT),
    (2.01, COMMAND_LEFT),
    (-2.01, COMMAND_RIGHT),
])
def test_derive_command_at_threshold(last_y: float, expected: int) -> None:
    assert derive_command(make_future(last_y), THRESHOLD) == expected


def test_derive_command_uses_only_the_last_pose() -> None:
    swerve_then_back = make_future(last_y=0.3, other_y=9.0)   # wide detour, ends on the line
    assert derive_command(swerve_then_back, THRESHOLD) == COMMAND_STRAIGHT


def test_derive_command_threshold_is_a_parameter() -> None:
    future = make_future(3.0)
    assert derive_command(future, 2.0) == COMMAND_LEFT
    assert derive_command(future, 4.0) == COMMAND_STRAIGHT


# --- command_one_hot ---------------------------------------------------------

@pytest.mark.parametrize("command, expected", [
    (COMMAND_LEFT, [1.0, 0.0, 0.0, 0.0]),
    (COMMAND_STRAIGHT, [0.0, 1.0, 0.0, 0.0]),
    (COMMAND_RIGHT, [0.0, 0.0, 1.0, 0.0]),
])
def test_command_one_hot(command: int, expected: list[float]) -> None:
    result = command_one_hot(command)
    assert result == expected
    assert len(result) == ONE_HOT_DIM
    assert all(isinstance(v, float) for v in result)


@pytest.mark.parametrize("command", [COMMAND_UNKNOWN, -1, 4, 7])
def test_command_one_hot_rejects_everything_but_the_three_commands(command: int) -> None:
    with pytest.raises(ValueError):
        command_one_hot(command)


# --- ego_velocity ------------------------------------------------------------

def test_ego_velocity_is_forward_only() -> None:
    assert ego_velocity(make_ego(t=20, speed=6.0, accel=0.0, yaw_rate=-0.5), 20) == (6.0, 0.0)


def test_ego_velocity_reads_the_requested_step() -> None:
    ego = make_ego(t=30, speed=4.0, accel=0.0, yaw_rate=0.0)
    assert ego_velocity(ego, 30) == (4.0, 0.0)          # other steps hold FILLER


# --- ego_acceleration --------------------------------------------------------

def test_ego_acceleration_right_turn_while_braking() -> None:
    # a_x = -1.5 from the file; a_y = 6 * -0.5 = -3.0 (negative: towards the right)
    ego = make_ego(t=20, speed=6.0, accel=-1.5, yaw_rate=-0.5)
    assert ego_acceleration(ego, 20) == pytest.approx((-1.5, -3.0))


def test_ego_acceleration_left_turn_is_positive() -> None:
    # 10 m/s * 0.2 rad/s = 2.0 m/s^2 towards the left, the inside of the curve
    ego = make_ego(t=30, speed=10.0, accel=0.0, yaw_rate=0.2)
    assert ego_acceleration(ego, 30) == pytest.approx((0.0, 2.0))


def test_ego_acceleration_straight_has_no_lateral_part() -> None:
    assert ego_acceleration(make_ego(20, 8.0, 0.5, 0.0), 20) == pytest.approx((0.5, 0.0))


def test_ego_acceleration_standing_still_has_no_lateral_part() -> None:
    assert ego_acceleration(make_ego(20, 0.0, 0.0, 0.3), 20) == pytest.approx((0.0, 0.0))   # 0 m/s * 0.3


# --- build_status_feature ----------------------------------------------------

def test_status_dim_is_eight() -> None:
    assert STATUS_DIM == 8                               # fixed by the pretrained planner


def test_status_feature_right_turn_while_braking() -> None:
    # command RIGHT = [0, 0, 1, 0]; v = (6, 0); a = (-1.5, -3.0)
    ego = make_ego(t=20, speed=6.0, accel=-1.5, yaw_rate=-0.5)
    assert build_status_feature(ego, 20, COMMAND_RIGHT) == pytest.approx([0, 0, 1, 0, 6.0, 0.0, -1.5, -3.0])


def test_status_feature_left_turn() -> None:
    ego = make_ego(t=30, speed=10.0, accel=0.0, yaw_rate=0.2)
    assert build_status_feature(ego, 30, COMMAND_LEFT) == pytest.approx([1, 0, 0, 0, 10.0, 0.0, 0.0, 2.0])


def test_status_feature_straight_driving() -> None:
    ego = make_ego(t=20, speed=8.0, accel=0.5, yaw_rate=0.0)
    assert build_status_feature(ego, 20, COMMAND_STRAIGHT) == pytest.approx([0, 1, 0, 0, 8.0, 0.0, 0.5, 0.0])


def test_status_feature_has_status_dim_floats() -> None:
    status = build_status_feature(make_ego(20, 5.0, 1.0, 0.1), 20, COMMAND_STRAIGHT)
    assert len(status) == STATUS_DIM
    assert all(isinstance(v, float) for v in status)
