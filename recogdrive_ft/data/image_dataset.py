"""
Add the VLM inputs to the samples of a DrivingDataset.

The images are decoded on request, so the DataLoader workers do this in parallel
to the GPU.
"""
from pathlib import Path
from typing import Any

from recogdrive_ft.data.driving_dataset import DrivingDataset
from recogdrive_ft.data.frames import read_frames, video_path
from recogdrive_ft.model.vlm_input import build_question, frame_to_pixel_values

FRAME_WIDTH, FRAME_HEIGHT = 960, 600


class ImageDataset:
    """A DrivingDataset whose samples also contain "pixel_values" and "question"."""

    def __init__(
        self, base: DrivingDataset, video_root: Path,
        frame_width: int = FRAME_WIDTH, frame_height: int = FRAME_HEIGHT,
    ) -> None:
        """
        :param base: dataset that provides poses, command and status
        :param video_root: folder carla_szenarien
        :param frame_width: width of the front videos in pixels
        :param frame_height: height of the front videos in pixels
        """
        self.base = base
        self.video_root = video_root
        self.frame_width = frame_width
        self.frame_height = frame_height

    def __len__(self) -> int:
        """Return the number of samples of the base dataset."""
        return len(self.base)

    def __getitem__(self, i: int) -> dict[str, Any]:
        """
        Build sample i with its image tiles and question.

        :param i: sample number
        :return: the base sample plus "pixel_values" (tiles, 3, 448, 448), float32, of the
                 front frame at the anchor, and the prompt "question"
        :raises IndexError: if i is outside the dataset
        """
        sample = self.base[i]
        row = self.base.rows[self.base.indices[i][0]]
        path = video_path(self.video_root, row, "front")
        frame = read_frames(path, [sample["frame"]], self.frame_width, self.frame_height)[0]

        sample["pixel_values"] = frame_to_pixel_values(frame)
        sample["question"] = build_question(sample["history"], sample["command"])
        return sample
