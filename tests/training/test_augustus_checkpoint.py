"""Tests of recogdrive_ft.training.augustus_checkpoint with a tiny stand-in model."""
import pytest
import torch

from recogdrive_ft.training.augustus_checkpoint import load_checkpoint, save_checkpoint


def make_model(seed: int):
    """A frozen and a trainable layer, with an optimizer that has taken one step."""
    torch.manual_seed(seed)
    model = torch.nn.ModuleDict({"frozen": torch.nn.Linear(2, 2), "head": torch.nn.Linear(2, 1)})
    model["frozen"].requires_grad_(False)
    optimizer = torch.optim.AdamW(model["head"].parameters(), lr=0.1)
    model["head"](model["frozen"](torch.randn(3, 2))).sum().backward()
    optimizer.step()
    return model, optimizer


def test_only_trainable_weights_are_saved(tmp_path):
    model, optimizer = make_model(0)
    save_checkpoint(tmp_path / "last.pt", model, optimizer, step=7)
    saved = torch.load(tmp_path / "last.pt")
    assert set(saved) == {"model", "optimizer", "step"}
    assert set(saved["model"]) == {"head.weight", "head.bias"}
    assert torch.equal(saved["model"]["head.weight"], model["head"].weight)
    assert not saved["model"]["head.weight"].requires_grad
    assert [p.name for p in tmp_path.iterdir()] == ["last.pt"]


def test_round_trip(tmp_path):
    model, optimizer = make_model(0)
    save_checkpoint(tmp_path / "last.pt", model, optimizer, step=7)
    other, other_optimizer = make_model(1)
    frozen_before = other["frozen"].weight.clone()
    assert load_checkpoint(tmp_path / "last.pt", other, other_optimizer) == 7
    assert torch.equal(other["head"].weight, model["head"].weight)
    assert torch.equal(other["head"].bias, model["head"].bias)
    assert torch.equal(other["frozen"].weight, frozen_before)
    state, other_state = (o.state_dict()["state"][0]["exp_avg"] for o in (optimizer, other_optimizer))
    assert torch.equal(state, other_state)


def test_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    model, optimizer = make_model(0)
    save_checkpoint(tmp_path / "last.pt", model, optimizer, step=1)
    original = torch.save

    def interrupted(value, path):
        original("half a file", path)
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(OSError):
        save_checkpoint(tmp_path / "last.pt", model, optimizer, step=2)
    assert torch.load(tmp_path / "last.pt")["step"] == 1


def test_other_trainable_weights_are_refused(tmp_path):
    model, optimizer = make_model(0)
    save_checkpoint(tmp_path / "last.pt", model, optimizer, step=7)
    model["frozen"].requires_grad_(True)        # now more is trainable than was saved
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "last.pt", model, optimizer)
