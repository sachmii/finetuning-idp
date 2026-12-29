"""Tests of the training loop in recogdrive_ft.augustus.train."""
from types import SimpleNamespace

import pytest
import torch

from recogdrive_ft.augustus import train


class Model(torch.nn.Module):
    """One linear layer; remembers whether it was in training mode in every step."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(3, 3)
        self.modes = []

    def forward(self, x):
        self.modes.append(self.training)
        return SimpleNamespace(loss=self.head(x).float().pow(2).mean())


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Call train with 3 batches per epoch and given validation losses, record the saves."""
    saves = []
    real_save = train.save_checkpoint

    def recording_save(path, model, optimizer, step):
        saves.append((path.name, step))
        real_save(path, model, optimizer, step)

    monkeypatch.setattr(train, "save_checkpoint", recording_save)

    def call(val_losses, **kwargs):
        remaining = list(val_losses)
        val_loader = [{"x": torch.zeros(1, 3)}]

        def fake_validation(model, loader, device, seed):
            assert loader is val_loader, "validation must use val_loader"
            return remaining.pop(0)

        monkeypatch.setattr(train, "validation_loss", fake_validation)
        model = Model().eval()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        loader = [{"x": torch.ones(2, 3)} for _ in range(3)]
        steps = train.train(
            model, loader, val_loader, optimizer, scheduler, "cpu", tmp_path / "out",
            epochs=2, save_every=2, val_seed=0, **kwargs)
        return SimpleNamespace(steps=steps, model=model, scheduler=scheduler, saves=saves,
                               out=tmp_path / "out", unused=remaining)

    return call


def test_full_run(run):
    result = run([5.0, 3.0, 4.0])
    assert result.steps == 6
    assert result.model.modes == [True] * 6
    assert result.scheduler.last_epoch == 6
    assert result.unused == []
    assert result.saves == [("best.pt", 0), ("last.pt", 2), ("best.pt", 3),
                            ("last.pt", 4), ("last.pt", 6), ("last.pt", 6)]
    assert torch.load(result.out / "best.pt")["step"] == 3
    assert torch.load(result.out / "last.pt")["step"] == 6


def test_resumed_run_does_the_remaining_steps(run):
    result = run([5.0, 6.0], start_step=4)
    assert result.steps == 6
    assert len(result.model.modes) == 2
    assert result.unused == []
    assert result.saves == [("best.pt", 4), ("last.pt", 6), ("last.pt", 6)]


def test_validates_within_an_epoch(run):
    result = run([5.0, 4.0, 4.5, 3.0, 3.5], val_every=2)        # steps 0, 2, 3, 4 and 6
    assert result.unused == []
    assert result.model.modes == [True] * 6
    assert result.saves == [("best.pt", 0), ("last.pt", 2), ("best.pt", 2),
                            ("last.pt", 4), ("best.pt", 4), ("last.pt", 6), ("last.pt", 6)]
