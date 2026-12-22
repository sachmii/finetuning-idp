import pytest
import torch

from recogdrive_ft.data.collate import collate


def make_sample(stem: str, t: int, scale: float, command: int, pixel_value: float, out_of_range_from: int = 8) -> dict:
    return {
        "stem": stem,
        "t": t,
        "frame": t,
        "history": [(-15.0, 0.0, 0.0), (-10.0, 0.0, 0.0), (-5.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
        "future": [(scale * k, 0.5, 0.1) for k in range(1, 9)],
        "command": command,
        "status": [0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 0.5, float(command)],
        "future_out_of_range": [k >= out_of_range_from for k in range(8)],
        "pixel_values": torch.full((2, 3, 4, 4), pixel_value),
        "question": f"question {stem}",
    }


@pytest.fixture
def batch() -> dict:
    samples = [
        make_sample("a", 15, 5.0, 1, 0.0),
        make_sample("b", 20, 3.0, 0, 1.0, out_of_range_from=6),
    ]
    return collate(samples)


def test_shapes_and_dtypes(batch: dict) -> None:
    expected = {
        "history": ((2, 4, 3), torch.float32),
        "future": ((2, 8, 3), torch.float32),
        "status": ((2, 8), torch.float32),
        "command": ((2,), torch.int64),
        "t": ((2,), torch.int64),
        "future_out_of_range": ((2, 8), torch.bool),
        "pixel_values": ((2, 2, 3, 4, 4), torch.float32),
    }
    for key, (shape, dtype) in expected.items():
        assert tuple(batch[key].shape) == shape, key
        assert batch[key].dtype == dtype, key


def test_keys(batch: dict) -> None:
    assert set(batch) == {
        "history", "future", "status", "command", "t", "future_out_of_range",
        "pixel_values", "stem", "question",
    }


def test_values_and_order(batch: dict) -> None:
    assert batch["history"][0, 0].tolist() == [-15.0, 0.0, 0.0]
    assert batch["future"][0, 2].tolist() == [15.0, 0.5, pytest.approx(0.1)]   # sample a, k = 3, 5 * 3
    assert batch["future"][1, 2, 0].item() == 9.0                                # sample b, k = 3, 3 * 3
    assert batch["status"][1, 7].item() == 0.0 and batch["status"][0, 7].item() == 1.0
    assert batch["command"].tolist() == [1, 0]
    assert batch["t"].tolist() == [15, 20]


def test_out_of_range_mask(batch: dict) -> None:
    assert not batch["future_out_of_range"][0].any()
    assert batch["future_out_of_range"][1].tolist() == [False] * 6 + [True] * 2


def test_images_are_stacked_in_order(batch: dict) -> None:
    assert batch["pixel_values"][0].eq(0.0).all()
    assert batch["pixel_values"][1].eq(1.0).all()


def test_strings_stay_lists(batch: dict) -> None:
    assert batch["stem"] == ["a", "b"]
    assert batch["question"] == ["question a", "question b"]


def test_batch_of_one() -> None:
    batch = collate([make_sample("a", 15, 5.0, 1, 0.0)])
    assert tuple(batch["future"].shape) == (1, 8, 3)
    assert tuple(batch["pixel_values"].shape) == (1, 2, 3, 4, 4)
    assert batch["stem"] == ["a"]


def test_pixel_dtype_is_kept() -> None:
    sample = make_sample("a", 15, 5.0, 1, 0.0)
    sample["pixel_values"] = sample["pixel_values"].to(torch.bfloat16)
    assert collate([sample])["pixel_values"].dtype == torch.bfloat16


def test_empty_list() -> None:
    with pytest.raises(ValueError):
        collate([])
