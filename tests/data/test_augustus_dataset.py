"""Tests for recogdrive_ft.data.augustus_dataset. Synthetic data, no videos, no model."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from recogdrive_ft.data import augustus_dataset as module

ROW = {"clip_dir": "set/clip", "stem": "clip", "n_steps": "80"}


def processor_output() -> dict:
    return {
        "input_ids": torch.tensor([[0, 5, 6, 7]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1]]),
        "pixel_values_videos": torch.zeros(8, 3),
        "video_grid_thw": torch.tensor([[2, 32, 128]]),
    }


def make_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs) -> module.AugustusDataset:
    """A dataset over one clip: straight drive with 1 m per step, all heavy steps replaced."""
    folder = tmp_path / "set/clip"
    folder.mkdir(parents=True)
    lines = ["step,t_s,frame,x,y,yaw,speed,accel,yaw_rate"]
    lines += [f"{i},{i / 10},{100 + i},{i},0,0,10,0,0" for i in range(80)]
    (folder / "clip_ego.csv").write_text("\n".join(lines) + "\n")

    monkeypatch.setattr(module.augustus_input, "recording_maps", lambda rig: "maps")
    monkeypatch.setattr(module.multiview, "read_views", lambda root, row, frames, cameras, width, height: frames)
    monkeypatch.setattr(module.augustus_input, "to_augustus_cameras", lambda views, maps: (views, maps))
    monkeypatch.setattr(module.augustus_input, "stitch_views", lambda views: views)
    monkeypatch.setattr(
        module.augustus_processor, "build_inputs",
        lambda processor, images, prompt: processor.seen.update(images=images, prompt=prompt) or processor_output(),
    )
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0), seen={})

    return module.AugustusDataset(
        [ROW], tmp_path, tmp_path, {}, processor, "{driving_command}|{ego_dynamic_state}|{historical_x_y_angle}",
        **kwargs,
    )


def test_batch_dimension_is_removed_and_padding_is_ignored() -> None:
    sample = module.to_sample(processor_output(), np.zeros((8, 3), np.float32), pad_id=0)

    assert sample["input_ids"].tolist() == [0, 5, 6, 7]
    assert sample["labels"].tolist() == [-100, 5, 6, 7]
    assert sample["attention_mask"].shape == (4,)
    assert sample["video_grid_thw"].shape == (3,)
    assert sample["pixel_values_videos"].shape == (8, 3)
    assert isinstance(sample["actions"], torch.Tensor) and sample["actions"].shape == (8, 3)


def test_sample_is_built_from_the_anchor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = make_dataset(tmp_path, monkeypatch)

    sample = dataset[1]
    t = dataset.indices[1][1]

    assert sample["actions"][:, 0].tolist() == [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
    assert dataset.processor.seen["images"] == ([85 + t, 90 + t, 95 + t, 100 + t], "maps")
    assert dataset.processor.seen["prompt"].startswith("GO FORWARD|vx: 10.00 m/s")


def test_fast_samples_can_be_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    everything = make_dataset(tmp_path / "a", monkeypatch)
    nothing = make_dataset(tmp_path / "b", monkeypatch, max_forward_m=39.0)
    all_kept = make_dataset(tmp_path / "c", monkeypatch, max_forward_m=40.0)

    assert len(everything) > 0
    assert len(nothing) == 0
    assert len(all_kept) == len(everything)
