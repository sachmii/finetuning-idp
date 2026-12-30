"""Tests of scripts.export_augustus."""
import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.export_augustus import export_checkpoint, merge_weights


def weights():
    return {"head.weight": torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16),
            "backbone.weight": torch.tensor([4.0, 5.0], dtype=torch.bfloat16)}


def test_replaces_trained_tensors_in_the_type_of_the_base():
    base = weights()
    # 1.0001 rounds to 1.0 in bfloat16, so only one value really changes
    merged, changed = merge_weights(base, {"head.weight": torch.tensor([1.0001, 2.5, 3.0])})

    assert merged["head.weight"].dtype == torch.bfloat16
    assert merged["head.weight"].tolist() == [1.0, 2.5, 3.0]
    assert merged["backbone.weight"].tolist() == [4.0, 5.0]
    assert changed == 1
    assert base["head.weight"].tolist() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("trained", [
    {"other.weight": torch.zeros(3)},
    {"head.weight": torch.zeros(1)},        # would broadcast silently
])
def test_rejects_tensors_that_do_not_fit(trained):
    with pytest.raises(ValueError):
        merge_weights(weights(), trained)


def test_writes_a_checkpoint_folder(tmp_path):
    source = tmp_path / "model/checkpoints/SFT"
    source.mkdir(parents=True)
    (source / "config.yaml").write_text("a: 1")
    save_file(weights(), source / "model.safetensors", metadata={"format": "pt"})
    torch.save({"model": {"head.weight": torch.tensor([7.0, 2.0, 3.0])}, "step": 9}, tmp_path / "best.pt")

    result = export_checkpoint(tmp_path / "model", tmp_path / "best.pt", tmp_path / "out")

    assert result == (9, 1)
    assert (tmp_path / "out/config.yaml").read_text() == "a: 1"
    assert load_file(tmp_path / "out/model.safetensors")["head.weight"].tolist() == [7.0, 2.0, 3.0]
    assert load_file(source / "model.safetensors")["head.weight"].tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(FileExistsError):
        export_checkpoint(tmp_path / "model", tmp_path / "best.pt", tmp_path / "out")
