"""Tests for scripts.export_checkpoint."""

import copy

import pytest
import torch

from recogdrive_ft.model.planner import (UPSTREAM_DIR, build_planner, load_planner_weights, make_config,
                                         read_checkpoint)
from recogdrive_ft.training.checkpoint import save_checkpoint
from scripts.export_checkpoint import export_checkpoint

pytestmark = pytest.mark.skipif(not UPSTREAM_DIR.is_dir(), reason="upstream repository not found")


def test_exported_file_gives_back_exactly_the_trained_weights(tmp_path):
    torch.manual_seed(0)
    trained = build_planner(make_config())
    other = copy.deepcopy(trained)
    with torch.no_grad():
        for parameter in other.parameters():
            parameter.add_(1.0)
    save_checkpoint(tmp_path / "best.pt", trained, torch.optim.AdamW(trained.parameters()), 42)

    assert export_checkpoint(tmp_path / "best.pt", tmp_path / "best.ckpt") == 42
    load_planner_weights(other, read_checkpoint(tmp_path / "best.ckpt"))

    expected = trained.state_dict()
    assert all(torch.equal(value, expected[name]) for name, value in other.state_dict().items())
    assert sorted(file.name for file in tmp_path.iterdir()) == ["best.ckpt", "best.pt"]


def test_does_not_overwrite_an_existing_file(tmp_path):
    (tmp_path / "best.ckpt").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        export_checkpoint(tmp_path / "best.pt", tmp_path / "best.ckpt")
    assert (tmp_path / "best.ckpt").read_bytes() == b"keep"
