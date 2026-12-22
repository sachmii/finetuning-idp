"""Tests for image_dataset.py. They make a tiny 448x448 mp4 (one tile per frame) with ffmpeg."""
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from recogdrive_ft.data.driving_dataset import DrivingDataset
from recogdrive_ft.data.frames import read_frames
from recogdrive_ft.data.image_dataset import ImageDataset
from recogdrive_ft.model.vlm_input import build_question, frame_to_pixel_values

SIZE, N_STEPS = 448, 70      # 70 steps -> anchors 15, 20, 25

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture
def setup(tmp_path: Path) -> tuple[ImageDataset, Path]:
    row = {"clip_dir": "d0", "stem": "clip0", "n_steps": str(N_STEPS)}
    video_root, label_root = tmp_path / "videos", tmp_path / "labels"
    (video_root / "d0").mkdir(parents=True)
    (label_root / "d0").mkdir(parents=True)

    lines = ["step,t_s,frame,x,y,yaw,speed,accel,yaw_rate\n"]
    lines += [f"{i},{i / 10},{i},{float(i)},0.0,0.0,10.0,0.5,0.0\n" for i in range(N_STEPS)]
    (label_root / "d0" / "clip0_ego.csv").write_text("".join(lines))

    video = video_root / "d0" / "clip0_front.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={SIZE}x{SIZE}:rate=10",
         "-frames:v", str(N_STEPS), "-pix_fmt", "yuv420p", "-c:v", "libx264", str(video)],
        check=True,
    )
    base = DrivingDataset([row], label_root)
    return ImageDataset(base, video_root, SIZE, SIZE), video


def test_len(setup: tuple[ImageDataset, Path]) -> None:
    dataset, _ = setup
    assert len(dataset) == len(dataset.base) == 3


def test_keys_are_base_keys_plus_image_keys(setup: tuple[ImageDataset, Path]) -> None:
    dataset, _ = setup
    assert set(dataset[0]) == set(dataset.base[0]) | {"pixel_values", "question"}


def test_base_fields_are_unchanged(setup: tuple[ImageDataset, Path]) -> None:
    dataset, _ = setup
    sample, base_sample = dataset[1], dataset.base[1]
    for key in base_sample:
        assert sample[key] == base_sample[key], key


def test_pixel_values_shape(setup: tuple[ImageDataset, Path]) -> None:
    dataset, _ = setup
    pixel_values = dataset[0]["pixel_values"]
    assert tuple(pixel_values.shape) == (1, 3, 448, 448)
    assert pixel_values.dtype == torch.float32


def test_pixel_values_come_from_the_anchor_frame(setup: tuple[ImageDataset, Path]) -> None:
    dataset, video = setup
    for i, frame_index in enumerate([15, 20, 25]):
        expected = frame_to_pixel_values(read_frames(video, [frame_index], SIZE, SIZE)[0])
        assert torch.equal(dataset[i]["pixel_values"], expected)


def test_different_anchors_give_different_images(setup: tuple[ImageDataset, Path]) -> None:
    dataset, _ = setup
    assert not torch.equal(dataset[0]["pixel_values"], dataset[1]["pixel_values"])


def test_question(setup: tuple[ImageDataset, Path]) -> None:
    dataset, _ = setup
    sample = dataset[1]
    assert sample["question"] == build_question(sample["history"], sample["command"])


def test_index_past_end(setup: tuple[ImageDataset, Path]) -> None:
    dataset, _ = setup
    with pytest.raises(IndexError):
        dataset[len(dataset)]
