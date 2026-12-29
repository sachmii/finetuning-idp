"""Tests for recogdrive_ft.augustus.multiview."""
from pathlib import Path

import numpy as np
import pytest

from recogdrive_ft.augustus import multiview

ROW = {"clip_dir": "set/clip", "stem": "clip"}


def test_history_frames_are_half_a_second_apart_and_end_at_the_anchor() -> None:
    ego = {"frame": [100 + step for step in range(40)]}

    assert multiview.history_frames(ego, 20) == [105, 110, 115, 120]


def test_views_are_stacked_in_camera_order(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read(video: Path, indices: list[int], width: int, height: int) -> np.ndarray:
        value = multiview.SURROUND_FRONT.index(video.stem.removeprefix("clip_"))
        return np.full((len(indices), height, width, 3), value, np.uint8)

    monkeypatch.setattr(multiview, "read_frames", fake_read)

    views = multiview.read_views(Path("/data"), ROW, [5, 10], multiview.SURROUND_FRONT, width=4, height=2)

    assert views.shape == (3, 2, 2, 4, 3)
    assert [int(view.max()) for view in views] == [0, 1, 2]


def test_no_camera_raises() -> None:
    with pytest.raises(ValueError):
        multiview.read_views(Path("/data"), ROW, [0], (), width=4, height=2)
