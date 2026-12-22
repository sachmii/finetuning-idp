"""Unit tests for range_stats.py. Synthetic data only (files in tmp_path)."""
from pathlib import Path

import pytest

from recogdrive_ft.data.range_stats import count_by_origin, sample_clips

N_STEPS = 61                      # anchors 15 and 20 (stride 5) -> 2 samples per clip


def make_row(origin: str, stem: str, eligible: bool = True) -> dict:
    return {"origin": origin, "stem": stem, "clip_dir": origin, "train_eligible": str(eligible),
            "n_steps": str(N_STEPS)}


def write_ego(label_root: Path, row: dict, metres_per_step: float) -> None:
    """Write a straight clip along +x at a constant distance per step."""
    folder = label_root / row["clip_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["step,t_s,frame,x,y,yaw,speed,accel,yaw_rate"]
    for i in range(N_STEPS):
        lines.append(f"{i},{i / 10},{1000 + i},{i * metres_per_step},0.0,0.0,0.0,0.0,0.0")
    (folder / f"{row['stem']}_ego.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- sample_clips ------------------------------------------------------------

@pytest.fixture
def rows() -> list[dict]:
    result = [make_row("a", f"a{i}") for i in range(10)]
    result += [make_row("b", f"b{i}") for i in range(3)]
    result += [make_row("c", f"c{i}", eligible=False) for i in range(5)]
    return result


def test_sample_takes_at_most_per_origin(rows: list[dict]) -> None:
    sample = sample_clips(rows, 4, seed=0)
    counts = {o: sum(r["origin"] == o for r in sample) for o in ("a", "b", "c")}
    assert counts == {"a": 4, "b": 3, "c": 0}        # b has only 3, c is not eligible


def test_sample_has_no_duplicates(rows: list[dict]) -> None:
    sample = sample_clips(rows, 10, seed=0)
    stems = [r["stem"] for r in sample]
    assert len(stems) == len(set(stems)) == 13


def test_sample_is_reproducible(rows: list[dict]) -> None:
    assert sample_clips(rows, 4, seed=7) == sample_clips(rows, 4, seed=7)


def test_sample_depends_on_the_seed(rows: list[dict]) -> None:
    assert {r["stem"] for r in sample_clips(rows, 4, seed=1)} != {r["stem"] for r in sample_clips(rows, 4, seed=2)}


# --- count_by_origin ---------------------------------------------------------

def test_count_by_origin(tmp_path: Path) -> None:
    # 1 m per step: x of the last future pose = 40 m (inside).  2 m per step: 80 m (> 65.17, outside in x).
    slow, fast1, fast2 = make_row("slow", "s0"), make_row("fast", "f0"), make_row("fast", "f1")
    write_ego(tmp_path, slow, 1.0)
    write_ego(tmp_path, fast1, 2.0)
    write_ego(tmp_path, fast2, 2.0)

    stats = count_by_origin([slow, fast1, fast2], tmp_path)

    assert set(stats) == {"slow", "fast"}
    assert (stats["slow"]["samples"], stats["slow"]["out"], stats["slow"]["x"]) == (2, 0, 0)
    assert (stats["fast"]["samples"], stats["fast"]["out"], stats["fast"]["x"]) == (4, 4, 4)
    assert stats["fast"]["y"] == 0 and stats["fast"]["heading"] == 0


def test_count_by_origin_counts_a_sample_once_in_out(tmp_path: Path) -> None:
    row = make_row("fast", "f0")
    write_ego(tmp_path, row, 2.0)
    stats = count_by_origin([row], tmp_path)
    assert stats["fast"]["out"] == stats["fast"]["samples"] == 2     # "out" is not summed over channels
