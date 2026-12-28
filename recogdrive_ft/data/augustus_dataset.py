"""
Training samples of AUGUstus: model inputs and target trajectory per anchor step.

A sample has the same fields as in upstream's TransfusionDataset, without the
chain-of-thought text, so upstream's data collator can batch it.
"""
from pathlib import Path
from typing import Any

import torch

from recogdrive_ft.data import (
    augustus_input, augustus_processor, augustus_prompt, augustus_target, multiview,
)
from recogdrive_ft.data.dataset import ANCHOR_STRIDE, build_poses, ego_path, load_ego
from recogdrive_ft.data.driving_dataset import build_sample_index

IGNORE_LABEL = -100             # positions the text loss skips
FRAME_WIDTH, FRAME_HEIGHT = 960, 600
MAX_FORWARD_M = 50.0            # the checkpoint's action normalisation ends here


def to_sample(inputs: dict, actions: Any, pad_id: int) -> dict:
    """
    One training sample from the processor output and the target.

    :param inputs: tensors with batch dimension, from augustus_processor.build_inputs
    :param actions: float32 array (8, 3) from augustus_target.build_actions
    :param pad_id: padding token of the tokenizer
    :return: the inputs without batch dimension, plus "labels" and "actions" tensors
    """
    sample = {name: value.squeeze(0) for name, value in inputs.items()}
    sample["labels"] = sample["input_ids"].clone()
    sample["labels"][sample["labels"] == pad_id] = IGNORE_LABEL
    sample["actions"] = torch.from_numpy(actions)
    return sample


class AugustusDataset:
    """Map-style dataset over all samples of the given clips."""

    def __init__(
        self, rows: list[dict], video_root: Path, label_root: Path, rig_views: dict,
        processor: Any, template: str, stride: int = ANCHOR_STRIDE,
        max_forward_m: float | None = MAX_FORWARD_M,
    ) -> None:
        """
        :param rows: index rows of clips recorded with the same rig
        :param rig_views: the "views" of that rig in carla_szenarien/rig.json
        :param processor: AUGUstus processor
        :param template: content of prompts/default.txt
        :param max_forward_m: drop samples whose last future pose is further ahead, None keeps all
        """
        self.rows = rows
        self.video_root = video_root
        self.label_root = label_root
        self.processor = processor
        self.template = template
        self.maps = augustus_input.recording_maps(rig_views)
        self.indices = build_sample_index(rows, stride)
        if max_forward_m is not None:
            self.indices = self._within(max_forward_m)

    def _within(self, max_forward_m: float) -> list[tuple[int, int]]:
        """The indices whose last future pose is at most max_forward_m ahead."""
        kept, loaded, ego = [], None, None
        for row_index, t in self.indices:
            if row_index != loaded:
                loaded, ego = row_index, load_ego(ego_path(self.label_root, self.rows[row_index]))
            if build_poses(ego, t)[1][-1][0] <= max_forward_m:
                kept.append((row_index, t))
        return kept

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        """Sample i, see to_sample."""
        row_index, t = self.indices[i]
        row = self.rows[row_index]
        ego = load_ego(ego_path(self.label_root, row))

        frames = multiview.history_frames(ego, t)
        views = multiview.read_views(
            self.video_root, row, frames, multiview.SURROUND_FRONT, FRAME_WIDTH, FRAME_HEIGHT)
        images = augustus_input.stitch_views(augustus_input.to_augustus_cameras(views, self.maps))

        prompt = augustus_prompt.build_prompt(self.template, ego, t)
        inputs = augustus_processor.build_inputs(self.processor, images, prompt)
        return to_sample(inputs, augustus_target.build_actions(ego, t),
                         self.processor.tokenizer.pad_token_id)
