"""Tests for recogdrive_ft.training.train with a stand-in VLM on the CPU."""

import copy

import pytest
import torch

from recogdrive_ft.evaluation.evaluate import build_planner_inputs
from recogdrive_ft.model.planner import UPSTREAM_DIR, build_planner, make_config
from recogdrive_ft.training.planner_loss import planner_training_loss
from recogdrive_ft.training import train as train_module
from recogdrive_ft.training.checkpoint import save_checkpoint
from recogdrive_ft.training.train import train, train_step

pytestmark = pytest.mark.skipif(not UPSTREAM_DIR.is_dir(), reason="upstream repository not found")

SEED = 7
LR = 0.1


def vlm_features():
    """Short random hidden states in bfloat16, like the output type of the real VLM."""
    return torch.randn(2, 5, 1536, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)


class StubVlm:
    """Stand-in backbone that records what it was called with."""

    def encode(self, pixel_values, questions):
        self.pixel_values, self.questions = pixel_values, questions
        return vlm_features(), None


@pytest.fixture(scope="module")
def base_planner():
    torch.manual_seed(0)
    return build_planner(make_config())


@pytest.fixture
def planner(base_planner):
    return copy.deepcopy(base_planner).train()


def make_batch():
    """Two samples; the last waypoints of the first one are out of range."""
    generator = torch.Generator().manual_seed(2)
    steps = torch.arange(1.0, 9.0)
    out_of_range = torch.zeros(2, 8, dtype=torch.bool)
    out_of_range[0, 5:] = True
    return {
        "history": torch.randn(2, 4, 3, generator=generator),
        "status": torch.randn(2, 8, generator=generator),
        "command": torch.tensor([0, 1]),
        "future": torch.stack([4 * steps, 0.1 * steps, 0.01 * steps], dim=-1).repeat(2, 1, 1),
        "future_out_of_range": out_of_range,
        "pixel_values": torch.zeros(2, 1, 3, 4, 4),
        "question": ["first", "second"],
    }


def reference_loss(planner):
    """Masked loss of the batch with the same random seed, computed by hand from the parts."""
    batch = make_batch()
    inputs = build_planner_inputs(batch, torch.float32, "cpu")
    inputs["action"] = batch["future"]
    torch.manual_seed(SEED)
    return planner_training_loss(planner, vlm_features().float(), inputs, batch["future_out_of_range"])


def run_step(planner, optimizer, vlm=None):
    torch.manual_seed(SEED)
    return train_step(vlm or StubVlm(), planner, make_batch(), optimizer, "cpu")


def test_returns_the_loss_before_the_update(planner):
    expected = reference_loss(copy.deepcopy(planner)).item()
    loss = run_step(planner, torch.optim.SGD(planner.parameters(), lr=LR))
    assert isinstance(loss, float)
    assert loss == pytest.approx(expected, rel=1e-6)


def test_vlm_gets_one_tensor_and_one_question_per_sample(planner):
    vlm = StubVlm()
    run_step(planner, torch.optim.SGD(planner.parameters(), lr=LR), vlm)
    assert isinstance(vlm.pixel_values, list) and len(vlm.pixel_values) == 2
    assert vlm.questions == ["first", "second"]


def test_update_uses_only_the_gradient_of_this_batch(planner, monkeypatch):
    monkeypatch.setattr(train_module, "MAX_GRAD_NORM", float("inf"))     # compare with a plain SGD step
    reference = copy.deepcopy(planner)
    reference_loss(reference).backward()
    for parameter, other in zip(planner.parameters(), reference.parameters()):
        if other.grad is not None:
            parameter.grad = torch.full_like(parameter, 1000.0)     # left over from before

    run_step(planner, torch.optim.SGD(planner.parameters(), lr=LR))

    changed = 0
    for new, old in zip(planner.parameters(), reference.parameters()):
        expected = old if old.grad is None else old - LR * old.grad
        assert torch.allclose(new, expected, atol=1e-6)
        changed += int(not torch.equal(new, old))
    assert changed > 0


def test_clips_the_gradient_norm_before_the_update(planner, monkeypatch):
    monkeypatch.setattr(train_module, "MAX_GRAD_NORM", 0.01)
    optimizer = torch.optim.SGD(planner.parameters(), lr=LR)
    norms = []
    original_step = optimizer.step

    def recording_step():
        grads = [p.grad.norm() for p in planner.parameters() if p.grad is not None]
        norms.append(torch.stack(grads).norm().item())
        original_step()

    monkeypatch.setattr(optimizer, "step", recording_step)
    run_step(planner, optimizer)

    assert norms == [pytest.approx(0.01, rel=1e-3)]


def test_checkpoint_restores_weights_optimizer_and_step(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(2)).sum().backward()
    optimizer.step()
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, optimizer, 3)
    save_checkpoint(path, model, optimizer, 4)

    assert [file.name for file in tmp_path.iterdir()] == ["last.pt"]
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["step"] == 4
    assert torch.equal(checkpoint["planner"]["weight"], model.weight)
    assert checkpoint["optimizer"]["state"][0]["step"].item() == 1


def test_failed_write_keeps_the_old_checkpoint(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, optimizer, 1)

    def broken_save(obj, target):
        target.write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(train_module.torch, "save", broken_save)
    with pytest.raises(KeyboardInterrupt):
        save_checkpoint(path, model, optimizer, 2)
    assert torch.load(path, weights_only=True)["step"] == 1


class RecordingScheduler:
    """Stand-in scheduler that notes every call in a shared event list."""

    def __init__(self, events):
        self.events = events

    def step(self):
        self.events.append("schedule")


def run_training(monkeypatch, output_dir, batches, epochs, save_every, events=None,
                 val_losses=(9.0, 3.0, 2.0, 1.0), val_calls=None):
    """Run train with fake steps that return 6, 5, 4, ... and record the saved step counts."""
    losses = iter([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    val_values = iter(val_losses)
    saved = []
    events = [] if events is None else events

    def fake_step(*args):
        events.append("train")
        return next(losses)

    def fake_validation(vlm, planner, loader, device, seed):
        events.append("validate")
        if val_calls is not None:
            val_calls.append((loader, seed))
        return next(val_values)

    monkeypatch.setattr(train_module, "train_step", fake_step)
    monkeypatch.setattr(train_module, "validation_loss", fake_validation)
    monkeypatch.setattr(train_module, "save_checkpoint", lambda path, p, o, step: saved.append((path.name, step)))
    model = torch.nn.Linear(1, 1).eval()
    scheduler = RecordingScheduler(events)
    steps = train(None, model, list(range(batches)), "val loader", None, scheduler, "cpu", output_dir,
                  epochs, save_every, val_seed=SEED)
    return steps, saved, model


def test_train_counts_across_epochs_and_saves_on_the_way(monkeypatch, tmp_path):
    output_dir = tmp_path / "a" / "b"
    steps, saved, model = run_training(monkeypatch, output_dir, batches=3, epochs=2, save_every=2)
    assert steps == 6
    assert [step for name, step in saved if name == "last.pt"][:3] == [2, 4, 6]
    assert saved[-1] == ("last.pt", 6)
    assert output_dir.is_dir()
    assert model.training


def test_train_saves_after_the_last_step(monkeypatch, tmp_path):
    _, saved, _ = run_training(monkeypatch, tmp_path, batches=3, epochs=1, save_every=100)
    assert [entry for entry in saved if entry[0] == "last.pt"] == [("last.pt", 3)]


def test_train_prints_the_mean_loss_of_each_epoch(monkeypatch, tmp_path, capsys):
    run_training(monkeypatch, tmp_path, batches=3, epochs=2, save_every=100)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3
    assert lines[0] == "Epoch: 0, step count: 0, validation loss: 9.0000"
    assert lines[1].endswith("mean train loss: 5.0000, validation loss: 3.0000")
    assert lines[2].endswith("mean train loss: 2.0000, validation loss: 2.0000")


def test_train_advances_the_scheduler_once_after_every_step(monkeypatch, tmp_path):
    events = []
    run_training(monkeypatch, tmp_path, batches=3, epochs=2, save_every=100, events=events)
    assert events == ["validate"] + (["train", "schedule"] * 3 + ["validate"]) * 2


def test_train_validates_on_the_validation_loader_with_the_same_seed(monkeypatch, tmp_path):
    calls = []
    run_training(monkeypatch, tmp_path, batches=1, epochs=3, save_every=100, val_calls=calls)
    assert calls == [("val loader", SEED)] * 4


@pytest.mark.parametrize("val_losses, best_steps", [
    ((0.8, 0.7, 0.5, 0.6), [0, 2, 4]),      # the last epoch is worse
    ((0.8, 0.5, 0.6, 0.4), [0, 2, 6]),      # compared with the best so far, not with the previous epoch
    ((0.3, 0.5, 0.4, 0.6), [0]),            # training never improves on the released weights
    ((0.5, 0.5, 0.5, 0.5), [0]),            # equal is not better
])
def test_train_saves_best_only_after_a_new_lowest_validation_loss(monkeypatch, tmp_path, val_losses, best_steps):
    _, saved, _ = run_training(monkeypatch, tmp_path, batches=2, epochs=3, save_every=100, val_losses=val_losses)
    assert [step for name, step in saved if name == "best.pt"] == best_steps


@pytest.mark.parametrize("start_step, expected", [(0, 6), (3, 3), (4, 2), (6, 0)])
def test_resumed_run_does_only_the_remaining_steps(monkeypatch, tmp_path, start_step, expected):
    seen = []
    monkeypatch.setattr(train_module, "train_step", lambda vlm, planner, batch, *args: seen.append(batch) or 0.0)
    monkeypatch.setattr(train_module, "validation_loss", lambda *args: 1.0)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

    steps = train(None, model, [0, 1, 2], None, optimizer, scheduler, "cpu", tmp_path,
                  epochs=2, save_every=100, val_seed=0, start_step=start_step)

    assert steps == 6
    assert len(seen) == expected
    assert torch.load(tmp_path / "last.pt")["step"] == 6
