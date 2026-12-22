from pathlib import Path

import pytest

from recogdrive_ft.data.driving_dataset import DrivingDataset, build_sample_index
from recogdrive_ft.data.features import STATUS_DIM

HEADER = "step,t_s,frame,x,y,yaw,speed,accel,yaw_rate\n"


def make_rows(n_steps_list: list[int]) -> list[dict]:
    return [
        {"clip_dir": f"d{i}", "stem": f"clip{i}", "n_steps": str(n)}
        for i, n in enumerate(n_steps_list)
    ]


def write_ego(label_root: Path, row: dict, metres_per_step: float) -> None:
    """Straight line along x, constant speed, accel 0.5, no turning."""
    folder = label_root / row["clip_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for i in range(int(row["n_steps"])):
        x = i * metres_per_step
        speed = metres_per_step * 10.0
        lines.append(f"{i},{i / 10},{i},{x},0.0,0.0,{speed},0.5,0.0\n")
    (folder / f"{row['stem']}_ego.csv").write_text("".join(lines))


@pytest.fixture
def setup(tmp_path: Path) -> tuple[list[dict], Path]:
    # clip0: 70 steps -> anchors 15,20,25; clip1: 50 steps -> none;
    # clip2: 80 steps -> anchors 15,20,25,30,35
    rows = make_rows([70, 50, 80])
    write_ego(tmp_path, rows[0], 1.0)
    write_ego(tmp_path, rows[1], 1.0)
    write_ego(tmp_path, rows[2], 3.0)
    return rows, tmp_path


def test_build_sample_index() -> None:
    rows = make_rows([70, 50, 80])
    assert build_sample_index(rows, 5) == [(0, 15), (0, 20), (0, 25)] + [(2, t) for t in (15, 20, 25, 30, 35)]


def test_build_sample_index_stride() -> None:
    assert build_sample_index(make_rows([80]), 10) == [(0, 15), (0, 25), (0, 35)]


def test_build_sample_index_empty() -> None:
    assert build_sample_index([], 5) == []
    assert build_sample_index(make_rows([50]), 5) == []


def test_len(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    assert len(DrivingDataset(rows, root)) == 8


def test_len_with_stride(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    assert len(DrivingDataset(rows, root, stride=10)) == 2 + 3


def test_sample_keys(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    sample = DrivingDataset(rows, root)[0]
    assert set(sample) == {
        "stem", "t", "frame", "history", "future", "command", "status", "future_out_of_range",
    }


def test_sample_identity(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    ds = DrivingDataset(rows, root)
    assert (ds[1]["stem"], ds[1]["t"], ds[1]["frame"]) == ("clip0", 20, 20)
    # sample 3 is the first of clip2 (clip1 has no anchors)
    assert (ds[3]["stem"], ds[3]["t"], ds[3]["frame"]) == ("clip2", 15, 15)


def test_sample_poses(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    sample = DrivingDataset(rows, root)[1]  # clip0, t = 20
    assert sample["history"] == [(-15.0, 0.0, 0.0), (-10.0, 0.0, 0.0), (-5.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
    assert sample["future"] == [(5.0 * k, 0.0, 0.0) for k in range(1, 9)]


def test_sample_status(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    sample = DrivingDataset(rows, root)[1]
    assert sample["command"] == 1  # straight
    assert len(sample["status"]) == STATUS_DIM
    assert sample["status"] == [0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 0.5, 0.0]


def test_out_of_range_all_inside(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    assert DrivingDataset(rows, root)[1]["future_out_of_range"] == [False] * 8


def test_out_of_range_per_waypoint(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    # clip2, t = 15, 3 m per step: future x = 15, 30, 45, 60, 75, 90, 105, 120
    sample = DrivingDataset(rows, root)[3]
    assert [p[0] for p in sample["future"]] == [15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0, 120.0]
    assert sample["future_out_of_range"] == [False] * 4 + [True] * 4


def test_index_past_end(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    ds = DrivingDataset(rows, root)
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_last_sample(setup: tuple[list[dict], Path]) -> None:
    rows, root = setup
    ds = DrivingDataset(rows, root)
    assert (ds[len(ds) - 1]["stem"], ds[len(ds) - 1]["t"]) == ("clip2", 35)
