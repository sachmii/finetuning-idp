"""Tests for recogdrive_ft.training.validation with a stand-in VLM on the CPU."""

import copy

import pytest
import torch

from recogdrive_ft.evaluation.evaluate import build_planner_inputs
from recogdrive_ft.model.planner import UPSTREAM_DIR, build_planner, make_config
from recogdrive_ft.training import validation as validation_module
from recogdrive_ft.training.planner_loss import planner_training_loss
from recogdrive_ft.training.validation import validation_loss

pytestmark = pytest.mark.skipif(not UPSTREAM_DIR.is_dir(), reason="upstream repository not found")

SEED = 7


def vlm_features(batch_size):
    """Short fixed hidden states in bfloat16, like the output type of the real VLM."""
    generator = torch.Generator().manual_seed(1)
    return torch.randn(batch_size, 5, 1536, generator=generator).to(torch.bfloat16)


class StubVlm:
    """Stand-in backbone without any randomness."""

    def encode(self, pixel_values, questions):
        return vlm_features(len(pixel_values)), None


@pytest.fixture(scope="module")
def base_planner():
    torch.manual_seed(0)
    return build_planner(make_config())


@pytest.fixture
def planner(base_planner):
    return copy.deepcopy(base_planner).train()


def make_batch(batch_size=2, invalid=()):
    """Batch as built by collate; invalid lists the (sample, waypoint) slices out of range."""
    generator = torch.Generator().manual_seed(2)
    steps = torch.arange(1.0, 9.0)
    out_of_range = torch.zeros(batch_size, 8, dtype=torch.bool)
    for index in invalid:
        out_of_range[index] = True
    return {
        "history": torch.randn(batch_size, 4, 3, generator=generator),
        "status": torch.randn(batch_size, 8, generator=generator),
        "command": torch.zeros(batch_size, dtype=torch.long),
        "future": torch.stack([4 * steps, 0.1 * steps, 0.01 * steps], dim=-1).repeat(batch_size, 1, 1),
        "future_out_of_range": out_of_range,
        "pixel_values": torch.zeros(batch_size, 1, 3, 4, 4),
        "question": ["question"] * batch_size,
    }


def two_batches():
    """32 valid waypoints in the first batch, 8 in the second one."""
    first = make_batch(5, invalid=[(4, slice(None))])
    second = make_batch(2, invalid=[(slice(None), slice(4, None))])
    return [first, second]


def fake_losses(monkeypatch, values):
    """Replace the loss by fixed values and record the planner mode and gradient mode."""
    values = iter(values)
    calls = []

    def fake(planner, hidden_states, inputs, out_of_range):
        calls.append((planner.training, torch.is_grad_enabled()))
        return torch.tensor(next(values))

    monkeypatch.setattr(validation_module, "planner_training_loss", fake)
    return calls


def reference_loss(planner, batches, seed):
    """Weighted loss computed by hand from the parts, seeded once for all batches."""
    planner = copy.deepcopy(planner).eval()
    torch.manual_seed(seed)
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in batches:
            inputs = build_planner_inputs(batch, torch.float32, "cpu")
            inputs["action"] = batch["future"]
            features = vlm_features(len(batch["question"])).float()
            loss = planner_training_loss(planner, features, inputs, batch["future_out_of_range"])
            valid = int((~batch["future_out_of_range"]).sum())
            total, count = total + loss.item() * valid, count + valid
    return total / count


def test_every_valid_waypoint_counts_equally(planner, monkeypatch):
    fake_losses(monkeypatch, [0.10, 0.40])
    result = validation_loss(StubVlm(), planner, two_batches(), "cpu", SEED)
    assert isinstance(result, float)
    assert result == pytest.approx(0.16)        # (0.10 * 32 + 0.40 * 8) / 40


def test_matches_the_loss_computed_by_hand(planner):
    batches = [make_batch(), make_batch()]      # equal batches must still get different noise
    expected = reference_loss(planner, batches, SEED)
    result = validation_loss(StubVlm(), planner, batches, "cpu", SEED)
    assert result == pytest.approx(expected, rel=1e-6)


def test_value_depends_on_the_seed_and_not_on_the_previous_random_state(planner):
    torch.manual_seed(100)
    first = validation_loss(StubVlm(), planner, two_batches(), "cpu", SEED)
    torch.manual_seed(200)
    second = validation_loss(StubVlm(), planner, two_batches(), "cpu", SEED)
    other_seed = validation_loss(StubVlm(), planner, two_batches(), "cpu", SEED + 1)
    assert first == second
    assert first != other_seed


def test_random_state_continues_as_before(planner):
    torch.manual_seed(100)
    expected = torch.rand(5)
    torch.manual_seed(100)
    validation_loss(StubVlm(), planner, two_batches(), "cpu", SEED)
    assert torch.equal(torch.rand(5), expected)


@pytest.mark.parametrize("training", [True, False])
def test_runs_in_eval_mode_without_gradients_and_restores_the_mode(planner, monkeypatch, training):
    planner.train(training)
    calls = fake_losses(monkeypatch, [1.0, 1.0])
    validation_loss(StubVlm(), planner, two_batches(), "cpu", SEED)
    assert calls == [(False, False)] * 2
    assert planner.training is training


def test_changes_no_weights_and_leaves_no_gradients(planner):
    before = copy.deepcopy(planner.state_dict())
    validation_loss(StubVlm(), planner, two_batches(), "cpu", SEED)
    assert all(torch.equal(value, before[name]) for name, value in planner.state_dict().items())
    assert all(parameter.grad is None for parameter in planner.parameters())
