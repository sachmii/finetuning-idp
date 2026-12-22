"""Unit tests for frames.py. The video tests make a tiny mp4 with ffmpeg in tmp_path."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from recogdrive_ft.data.frames import read_frames, select_expression, video_path

WIDTH, HEIGHT, N_FRAMES = 64, 48, 20

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


# --- video_path --------------------------------------------------------------

@pytest.mark.parametrize("camera", ["front", "front_left"])
def test_video_path(camera: str) -> None:
    row = {"clip_dir": "div1000_r1/dk2/scenario_00", "stem": "scenario_00_ego_1"}
    expected = Path(f"/videos/div1000_r1/dk2/scenario_00/scenario_00_ego_1_{camera}.mp4")
    assert video_path(Path("/videos"), row, camera) == expected


# --- select_expression -------------------------------------------------------

def test_select_expression_one_index() -> None:
    assert select_expression([15]) == r"eq(n\,15)"


def test_select_expression_several_indices() -> None:
    assert select_expression([15, 20, 25]) == r"eq(n\,15)+eq(n\,20)+eq(n\,25)"


@pytest.mark.parametrize("indices", [[], [20, 15], [15, 15], [0, 5, 3]])
def test_select_expression_rejects_bad_indices(indices: list[int]) -> None:
    with pytest.raises(ValueError):
        select_expression(indices)


# --- read_frames -------------------------------------------------------------

@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 20-frame test video where every frame looks different."""
    path = tmp_path_factory.mktemp("video") / "test.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={WIDTH}x{HEIGHT}:rate=10",
                    "-frames:v", str(N_FRAMES), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def all_frames(video: Path) -> np.ndarray:
    """Every frame, decoded in one go (the reference to compare with)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


@needs_ffmpeg
def test_reference_has_all_frames(all_frames: np.ndarray) -> None:
    assert all_frames.shape == (N_FRAMES, HEIGHT, WIDTH, 3)
    assert not np.array_equal(all_frames[2], all_frames[7])           # the frames really differ


@needs_ffmpeg
def test_read_frames_shape_and_type(video: Path) -> None:
    frames = read_frames(video, [2, 7, 15], WIDTH, HEIGHT)
    assert frames.shape == (3, HEIGHT, WIDTH, 3)
    assert frames.dtype == np.uint8


@needs_ffmpeg
def test_read_frames_returns_the_requested_frames_in_order(video: Path, all_frames: np.ndarray) -> None:
    frames = read_frames(video, [2, 7, 15], WIDTH, HEIGHT)
    for position, index in enumerate([2, 7, 15]):
        assert np.array_equal(frames[position], all_frames[index])


@needs_ffmpeg
@pytest.mark.parametrize("index", [0, N_FRAMES - 1])
def test_read_frames_single_frame_at_the_edges(video: Path, all_frames: np.ndarray, index: int) -> None:
    frames = read_frames(video, [index], WIDTH, HEIGHT)
    assert frames.shape == (1, HEIGHT, WIDTH, 3)
    assert np.array_equal(frames[0], all_frames[index])


@needs_ffmpeg
def test_read_frames_rejects_an_index_beyond_the_video(video: Path) -> None:
    with pytest.raises(ValueError):
        read_frames(video, [5, N_FRAMES + 30], WIDTH, HEIGHT)          # the video has only 20 frames


@needs_ffmpeg
def test_read_frames_rejects_unsorted_indices(video: Path) -> None:
    with pytest.raises(ValueError):
        read_frames(video, [7, 2], WIDTH, HEIGHT)
