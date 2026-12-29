"""Tests of recogdrive_ft.training.augustus_validation with a tiny stand-in model."""
from types import SimpleNamespace

import pytest
import torch

from recogdrive_ft.training import augustus_validation


class Model(torch.nn.Module):
    """Loss is mean(x * weight) over the batch, plus random noise if noise is set."""

    def __init__(self, noise: float = 0.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.noise = noise
        self.states = []

    def forward(self, x, actions):
        self.states.append((self.training, torch.is_grad_enabled(), torch.is_autocast_cpu_enabled()))
        return SimpleNamespace(loss=(x * self.weight).float().mean() + self.noise * torch.rand(()))


def make_loader() -> list:
    """Two batches of different size; the mean over all three samples is 3."""
    return [{"x": torch.tensor([1.0, 3.0]), "actions": torch.zeros(2, 8, 3)},
            {"x": torch.tensor([5.0]), "actions": torch.zeros(1, 8, 3)}]


def test_mean_per_sample():
    loss = augustus_validation.validation_loss(Model(), make_loader(), "cpu", seed=0)
    assert isinstance(loss, float)
    assert loss == pytest.approx(3.0)


def test_eval_without_gradients_under_autocast_and_mode_restored():
    model = Model().train()
    augustus_validation.validation_loss(model, make_loader(), "cpu", seed=0)
    assert model.states == [(False, False, True)] * 2
    assert model.training
    model.eval()
    augustus_validation.validation_loss(model, make_loader(), "cpu", seed=0)
    assert not model.training


def test_same_seed_same_value_and_random_state_kept():
    model, loader = Model(noise=1.0), make_loader()
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    first = augustus_validation.validation_loss(model, loader, "cpu", seed=7)
    assert torch.equal(torch.rand(3), expected_next)
    assert augustus_validation.validation_loss(model, loader, "cpu", seed=7) == first
    assert augustus_validation.validation_loss(model, loader, "cpu", seed=8) != first
