"""Add the image input to the samples of a DrivingDataset.

DrivingDataset knows poses, command and status. The VLM additionally needs the
front-camera tiles at the anchor step and the question text; both are built here
on request, so a DataLoader worker does the decoding in parallel to the GPU.
"""
from pathlib import Path
from typing import Any

from recogdrive_ft.driving_dataset import DrivingDataset
from recogdrive_ft.frames import read_frames, video_path
from recogdrive_ft.vlm_input import build_question, frame_to_pixel_values

FRAME_WIDTH, FRAME_HEIGHT = 960, 600


class ImageDataset:
    """A DrivingDataset whose samples also carry "pixel_values" and "question"."""

    def __init__(
        self, base: DrivingDataset, video_root: Path,
        frame_width: int = FRAME_WIDTH, frame_height: int = FRAME_HEIGHT,
    ) -> None:
        """
        :param base: the dataset that provides poses, command and status
        :param video_root: folder carla_szenarien
        :param frame_width: width of the front videos in pixels
        :param frame_height: height of the front videos in pixels
        """
        self.base = base
        self.video_root = video_root
        self.frame_width = frame_width
        self.frame_height = frame_height

    def __len__(self) -> int:
        """Number of samples (same as the base dataset)."""
        return len(self.base)

    def __getitem__(self, i: int) -> dict[str, Any]:
        """
        Build sample i of the base dataset and add
          "pixel_values": float32 tensor (tiles, 3, 448, 448) of the front frame at the anchor
          "question": the prompt text, see vlm_input.build_question

        :raises IndexError: if i is outside the dataset
        """
        sample = self.base[i]
        row = self.base.rows[self.base.indices[i][0]]
        path = video_path(self.video_root, row, "front")
        frame = read_frames(path, [sample["frame"]], self.frame_width, self.frame_height)[0]

        sample["pixel_values"] = frame_to_pixel_values(frame)
        sample["question"] = build_question(sample["history"], sample["command"])
        return sample
