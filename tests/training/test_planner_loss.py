"""Tests for recogdrive_ft.training.planner_loss with a randomly initialised planner on the CPU."""

import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature

from recogdrive_ft.model.planner import UPSTREAM_DIR, build_planner, make_config
from recogdrive_ft.training.planner_loss import planner_training_loss

pytestmark = pytest.mark.skipif(not UPSTREAM_DIR.is_dir(), reason="upstream repository not found")

SEED = 3


@pytest.fixture(scope="module")
def planner():
    torch.manual_seed(0)
    return build_planner(make_config()).eval()


def make_inputs():
    """Two samples with short random VLM features and a plausible target trajectory."""
    generator = torch.Generator().manual_seed(1)
    vl_features = torch.randn(2, 5, 1536, generator=generator)
    steps = torch.arange(1.0, 9.0)
    action = torch.stack([4 * steps, 0.1 * steps, 0.01 * steps], dim=-1).repeat(2, 1, 1)
    action_input = BatchFeature(data={
        "his_traj": torch.randn(2, 12, generator=generator),
        "status_feature": torch.randn(2, 8, generator=generator),
        "action": action,
    })
    return vl_features, action_input


def run_with_captured_output(planner, out_of_range):
    """Loss plus the predicted noise (taken from the decoder) and the true noise (same seed)."""
    vl_features, action_input = make_inputs()
    captured = []
    handle = planner.action_decoder.register_forward_hook(lambda m, i, o: captured.append(o.detach()))
    try:
        torch.manual_seed(SEED)
        loss = planner_training_loss(planner, vl_features, action_input, out_of_range)
    finally:
        handle.remove()
    torch.manual_seed(SEED)
    noise = torch.randn(2, 8, 3)
    return loss, captured[0], noise


def test_equals_upstream_forward_if_everything_is_in_range(planner):
    vl_features, action_input = make_inputs()
    torch.manual_seed(SEED)
    expected = planner(vl_features, action_input)["loss"]
    loss, _, _ = run_with_captured_output(planner, torch.zeros(2, 8, dtype=torch.bool))
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)


def test_out_of_range_waypoints_are_left_out(planner):
    out_of_range = torch.zeros(2, 8, dtype=torch.bool)
    out_of_range[0, 5:] = True
    out_of_range[1, 7] = True
    loss, pred_noise, noise = run_with_captured_output(planner, out_of_range)
    squared = (pred_noise - noise) ** 2
    kept = [squared[b, k] for b in range(2) for k in range(8) if not out_of_range[b, k]]
    assert len(kept) == 12
    assert loss.item() == pytest.approx(torch.stack(kept).mean().item(), rel=1e-6)


def test_loss_is_a_scalar_with_gradient(planner):
    loss, _, _ = run_with_captured_output(planner, torch.zeros(2, 8, dtype=torch.bool))
    assert loss.shape == ()
    assert loss.requires_grad
