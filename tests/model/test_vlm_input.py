import numpy as np
import pytest

from recogdrive_ft.model.vlm_input import (
    NUM_IMAGE_TOKEN,
    build_query,
    build_question,
    format_number,
    frame_to_pixel_values,
)

HISTORY = [(-15.0, 0.0, 0.0), (-10.0, 0.0, 0.0), (-5.5, 0.004, 0.0), (0.0, 0.0, 0.0)]


@pytest.mark.parametrize("value, expected", [
    (1.234, "+1.23"),
    (-0.5, "-0.50"),
    (-15.0, "-15.00"),
    (0.0, "0.0"),
    (0.004, "0.0"),     # rounds to 0.00
    (0.01, "0.0"),      # boundary: rounds to 0.01, which is not > 0.01
    (0.02, "+0.02"),
    (-0.02, "-0.02"),
])
def test_format_number(value: float, expected: str) -> None:
    assert format_number(value) == expected


@pytest.mark.parametrize("width, height, tiles", [
    (448, 448, 1),      # one tile, no thumbnail
    (896, 448, 3),      # 2x1 grid + thumbnail
    (960, 600, 7),      # 3x2 grid + thumbnail (our front camera)
])
def test_number_of_tiles(width: int, height: int, tiles: int) -> None:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    pixel_values = frame_to_pixel_values(frame)
    assert tuple(pixel_values.shape) == (tiles, 3, 448, 448)
    assert str(pixel_values.dtype) == "torch.float32"


def test_normalisation_black_and_white() -> None:
    black = frame_to_pixel_values(np.zeros((448, 448, 3), dtype=np.uint8))
    white = frame_to_pixel_values(np.full((448, 448, 3), 255, dtype=np.uint8))
    # (0 - mean) / std and (1 - mean) / std of the first channel: mean 0.485, std 0.229
    assert black[0, 0, 0, 0].item() == pytest.approx(-0.485 / 0.229, abs=1e-4)
    assert white[0, 0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229, abs=1e-4)


def test_question_history_text() -> None:
    question = build_question(HISTORY, 1)
    expected = (
        "   - t-3: (-15.00, 0.0, 0.0)    - t-2: (-10.00, 0.0, 0.0)"
        "    - t-1: (-5.50, 0.0, 0.0)    - t-0: (0.0, 0.0, 0.0)"
    )
    assert expected in question


@pytest.mark.parametrize("command, text", [(0, "[TURN LEFT]"), (1, "[GO STRAIGHT]"), (2, "[TURN RIGHT]")])
def test_question_command(command: int, text: str) -> None:
    assert text in build_question(HISTORY, command)


def test_question_structure() -> None:
    question = build_question(HISTORY, 1)
    assert question.startswith("<image>\nAs an autonomous driving system")
    assert question.count("<image>") == 1
    assert question.endswith("Maintain numerical precision to 2 decimal places")


@pytest.mark.parametrize("command", [-1, 3, 7])
def test_question_bad_command(command: int) -> None:
    with pytest.raises(ValueError):
        build_question(HISTORY, command)


@pytest.mark.parametrize("tiles", [1, 7])
def test_query_image_tokens(tiles: int) -> None:
    query = build_query(build_question(HISTORY, 1), tiles)
    assert query.count("<IMG_CONTEXT>") == NUM_IMAGE_TOKEN * tiles
    assert query.count("<img>") == 1 and query.count("</img>") == 1
    assert "<image>" not in query


def test_query_template() -> None:
    query = build_query(build_question(HISTORY, 1), 7)
    assert query.startswith("<|im_start|>system\n")
    assert "<|im_end|>\n<|im_start|>user\n<img>" in query
    assert query.endswith("<|im_end|>\n<|im_start|>assistant\n")
