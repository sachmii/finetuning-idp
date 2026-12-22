"""Tests for recogdrive_ft.training.losses."""

import pytest
import torch
import torch.nn.functional as F

from recogdrive_ft.training.losses import masked_mse

# errors per waypoint: [1, 4, 1] and [9, 9, 9]
TARGET = torch.zeros(1, 2, 3)
PRED = torch.tensor([[[1.0, 2.0, 1.0], [3.0, 3.0, 3.0]]])


def test_only_valid_waypoint_counts():
    valid = torch.tensor([[True, False]])
    assert masked_mse(PRED, TARGET, valid).item() == pytest.approx(2.0)


def test_other_waypoint_counts():
    valid = torch.tensor([[False, True]])
    assert masked_mse(PRED, TARGET, valid).item() == pytest.approx(9.0)


@pytest.mark.parametrize("channels", [1, 3, 5])
def test_all_valid_equals_mse_loss(channels):
    torch.manual_seed(0)
    pred, target = torch.randn(4, 8, channels), torch.randn(4, 8, channels)
    valid = torch.ones(4, 8, dtype=torch.bool)
    assert masked_mse(pred, target, valid).item() == pytest.approx(F.mse_loss(pred, target).item())


def test_mean_is_over_the_batch_not_per_sample():
    # sample 0 has two valid waypoints with error 1, sample 1 has one with error 4
    pred = torch.tensor([[[1.0], [1.0]], [[2.0], [7.0]]])
    valid = torch.tensor([[True, True], [True, False]])
    assert masked_mse(pred, torch.zeros_like(pred), valid).item() == pytest.approx(2.0)


def test_result_is_scalar():
    assert masked_mse(PRED, TARGET, torch.tensor([[True, True]])).shape == ()


def test_invalid_waypoints_get_no_gradient():
    pred = PRED.clone().requires_grad_()
    masked_mse(pred, TARGET, torch.tensor([[True, False]])).backward()
    assert torch.all(pred.grad[0, 1] == 0)
    assert torch.all(pred.grad[0, 0] != 0)
