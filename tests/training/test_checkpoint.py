"""Tests for recogdrive_ft.training.checkpoint."""
from pathlib import Path

import pytest
import torch

from recogdrive_ft.training.checkpoint import load_checkpoint
from recogdrive_ft.training.train import save_checkpoint


def make(lr: float) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    """Small model and AdamW optimizer with random weights."""
    model = torch.nn.Linear(3, 2)
    return model, torch.optim.AdamW(model.parameters(), lr=lr)


def saved_run(folder: Path, step: int) -> tuple[Path, torch.nn.Module, torch.optim.Optimizer]:
    """Train a model for one step and write its checkpoint."""
    model, optimizer = make(lr=0.5)
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    path = folder / "last.pt"
    save_checkpoint(path, model, optimizer, step)
    return path, model, optimizer


def test_returns_step(tmp_path: Path) -> None:
    path, _, _ = saved_run(tmp_path, step=1234)

    assert load_checkpoint(path, *make(lr=0.5)) == 1234


def test_restores_weights_in_place(tmp_path: Path) -> None:
    path, saved, _ = saved_run(tmp_path, step=1)
    model, optimizer = make(lr=0.5)
    weight = model.weight

    load_checkpoint(path, model, optimizer)

    assert model.weight is weight
    assert torch.equal(model.weight, saved.weight)
    assert torch.equal(model.bias, saved.bias)


def test_restores_optimizer_state(tmp_path: Path) -> None:
    path, _, saved = saved_run(tmp_path, step=1)
    model, optimizer = make(lr=0.1)

    load_checkpoint(path, model, optimizer)

    assert optimizer.param_groups[0]["lr"] == 0.5
    expected, actual = saved.state_dict()["state"], optimizer.state_dict()["state"]
    assert actual.keys() == expected.keys()
    for index in expected:
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(actual[index][key], expected[index][key])


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt", *make(lr=0.5))


def test_loads_gpu_file_without_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as patch:        # mark the saved tensors as GPU tensors
        patch.setattr(torch.serialization, "location_tag", lambda storage: "cuda:0")
        path, saved, _ = saved_run(tmp_path, step=7)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model, optimizer = make(lr=0.5)

    assert load_checkpoint(path, model, optimizer) == 7
    assert torch.equal(model.weight, saved.weight)
