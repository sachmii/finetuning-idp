"""Tests of recogdrive_ft.training.augustus_train with a tiny stand-in model."""
from types import SimpleNamespace

import pytest
import torch

from recogdrive_ft.training import augustus_train


class Model(torch.nn.Module):
    """Loss is factor * mean((head(frozen(x)) - actions)^2)."""

    def __init__(self, factor: float = 1.0):
        super().__init__()
        self.frozen = torch.nn.Linear(3, 3)
        self.frozen.requires_grad_(False)
        self.head = torch.nn.Linear(3, 3)
        self.factor = factor
        self.dtypes = []

    def forward(self, x, actions):
        prediction = self.head(self.frozen(x))
        self.dtypes.append(prediction.dtype)
        return SimpleNamespace(loss=self.factor * (prediction.float() - actions).pow(2).mean())


def make_batch() -> dict:
    torch.manual_seed(0)
    return {"x": torch.randn(4, 3), "actions": torch.randn(4, 3)}


def test_returns_loss_before_update_and_reduces_it():
    model, batch = Model(), make_batch()
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    first = augustus_train.train_step(model, batch, optimizer, "cpu")
    second = augustus_train.train_step(model, batch, optimizer, "cpu")
    assert isinstance(first, float)
    assert second < first
    assert model.dtypes[0] == torch.bfloat16      # forward pass under autocast


def test_frozen_weights_stay():
    model, batch = Model(), make_batch()
    before = model.frozen.weight.clone()
    augustus_train.train_step(model, batch, torch.optim.SGD(model.head.parameters(), lr=0.1), "cpu")
    assert torch.equal(model.frozen.weight, before)


def test_gradient_is_clipped_and_not_accumulated():
    model, batch = Model(factor=1000.0), make_batch()
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    for _ in range(2):
        before = torch.cat([p.detach().flatten().clone() for p in model.head.parameters()])
        augustus_train.train_step(model, batch, optimizer, "cpu")
        after = torch.cat([p.detach().flatten() for p in model.head.parameters()])
        # SGD step = lr * gradient, so its length is at most lr * MAX_GRAD_NORM
        assert (after - before).norm().item() == pytest.approx(0.1 * augustus_train.MAX_GRAD_NORM, rel=1e-3)
