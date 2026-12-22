import math

import pytest
import torch

from recogdrive_ft.evaluation.metrics import ade, fde, heading_error, position_error, wrap_angle

# Worked example (one sample, three waypoints), computed by hand:
#   position errors: 0, 1, sqrt(3^2 + 4^2) = 5   -> ADE 2, FDE 5
#   heading differences: 0.1, 0.2, 3.1 - (-3.0) = 6.1 -> wrapped to 6.1 - 2*pi = -0.18319
#   heading error: (0.1 + 0.2 + 0.18319) / 3 = 0.16106
PRED = torch.tensor([[[1.0, 0.0, 0.1], [2.0, 1.0, 0.2], [3.0, 4.0, 3.1]]])
TARGET = torch.tensor([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, -3.0]]])


def test_wrap_angle_inside_interval_is_unchanged():
    angle = torch.tensor([0.0, 0.5, -0.1, 3.0, -3.0])
    assert torch.allclose(wrap_angle(angle), angle, atol=1e-6)


def test_wrap_angle_large_positive_goes_negative():
    # 3.5 rad is more than pi, so it is the same direction as 3.5 - 2*pi
    assert wrap_angle(torch.tensor([3.5])).item() == pytest.approx(3.5 - 2 * math.pi, abs=1e-6)


def test_wrap_angle_large_negative_goes_positive():
    assert wrap_angle(torch.tensor([-7.0])).item() == pytest.approx(-7.0 + 2 * math.pi, abs=1e-6)


def test_wrap_angle_full_turn_is_zero():
    assert wrap_angle(torch.tensor([2 * math.pi])).item() == pytest.approx(0.0, abs=1e-5)


def test_wrap_angle_result_always_in_range():
    angle = torch.linspace(-20.0, 20.0, 1001)
    wrapped = wrap_angle(angle)
    assert wrapped.abs().max().item() <= math.pi + 1e-6


def test_wrap_angle_keeps_shape():
    assert wrap_angle(torch.zeros(2, 3, 4)).shape == (2, 3, 4)


def test_position_error_worked_example():
    assert torch.allclose(position_error(PRED, TARGET), torch.tensor([[0.0, 1.0, 5.0]]))


def test_position_error_shape():
    assert position_error(torch.zeros(5, 8, 3), torch.zeros(5, 8, 3)).shape == (5, 8)


def test_position_error_ignores_heading():
    pred = torch.zeros(1, 2, 3)
    target = torch.tensor([[[0.0, 0.0, 3.0], [0.0, 0.0, -3.0]]])
    assert torch.equal(position_error(pred, target), torch.zeros(1, 2))


def test_position_error_is_symmetric():
    assert torch.allclose(position_error(PRED, TARGET), position_error(TARGET, PRED))


def test_ade_worked_example():
    assert torch.allclose(ade(PRED, TARGET), torch.tensor([2.0]))


def test_ade_averages_over_time_not_over_batch():
    pred = torch.zeros(2, 2, 3)
    target = torch.tensor([[[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                           [[0.0, 5.0, 0.0], [0.0, 7.0, 0.0]]])
    assert torch.allclose(ade(pred, target), torch.tensor([2.0, 6.0]))


def test_fde_worked_example():
    assert torch.allclose(fde(PRED, TARGET), torch.tensor([5.0]))


def test_fde_keeps_one_value_per_sample():
    pred = torch.zeros(2, 1, 3)
    target = torch.tensor([[[1.0, 0.0, 0.0]], [[3.0, 0.0, 0.0]]])
    assert torch.allclose(fde(pred, target), torch.tensor([1.0, 3.0]))


def test_fde_uses_only_the_last_waypoint():
    pred = torch.zeros(1, 3, 3)
    target = torch.tensor([[[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    assert fde(pred, target).item() == 0.0
    assert ade(pred, target).item() == pytest.approx(20.0 / 3)


def test_heading_error_worked_example():
    expected = (0.1 + 0.2 + (2 * math.pi - 6.1)) / 3
    assert heading_error(PRED, TARGET).item() == pytest.approx(expected, abs=1e-5)


def test_heading_error_opposite_signs_do_not_cancel():
    pred = torch.zeros(1, 2, 3)
    target = torch.tensor([[[0.0, 0.0, 0.5], [0.0, 0.0, -0.5]]])
    assert heading_error(pred, target).item() == pytest.approx(0.5)


def test_heading_error_wraps_around_pi():
    pred = torch.tensor([[[0.0, 0.0, 3.1]]])
    target = torch.tensor([[[0.0, 0.0, -3.0]]])
    assert heading_error(pred, target).item() == pytest.approx(2 * math.pi - 6.1, abs=1e-5)


def test_heading_error_ignores_position():
    pred = torch.tensor([[[100.0, -50.0, 0.0]]])
    assert heading_error(pred, torch.zeros(1, 1, 3)).item() == 0.0


def test_heading_error_shape():
    assert heading_error(torch.zeros(3, 8, 3), torch.zeros(3, 8, 3)).shape == (3,)


def test_identical_trajectories_have_zero_error():
    traj = torch.randn(4, 8, 3)
    assert torch.equal(ade(traj, traj), torch.zeros(4))
    assert torch.equal(fde(traj, traj), torch.zeros(4))
    assert torch.equal(heading_error(traj, traj), torch.zeros(4))
