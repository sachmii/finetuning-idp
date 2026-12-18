"""Count how many samples leave the planner's normalization range, per origin.

Library part (sampling and counting). The command-line report is scripts/range_report.py.
"""
import random
from collections import Counter
from pathlib import Path

from recogdrive_ft.dataset import (
    ANCHOR_STRIDE,
    build_poses,
    ego_path,
    list_anchors,
    load_ego,
)
from recogdrive_ft.target_range import out_of_range_channels


def sample_clips(rows: list[dict], per_origin: int, seed: int) -> list[dict]:
    """
    Pick a reproducible random sample of clips, the same number from every origin.

    Only rows with train_eligible == "True" are considered. An origin with fewer
    eligible clips than per_origin contributes all of them. No clip appears twice.

    :param rows: list of index rows (dicts of str)
    :param per_origin: maximum number of clips to take from each origin
    :param seed: seed for the random choice; the same seed gives the same sample
    :return: the chosen rows
    """
    eligible = [row for row in rows if row["train_eligible"] == "True"]
    rng = random.Random(seed)   # one generator for all origins

    chosen = []
    for origin in sorted({row["origin"] for row in eligible}):   # sorted: reproducible order
        clips = [row for row in eligible if row["origin"] == origin]
        chosen.extend(rng.sample(clips, min(per_origin, len(clips))))

    return chosen


def count_by_origin(rows: list[dict], label_root: Path) -> dict[str, Counter]:
    """
    Count, per origin, the samples and how many of them leave the normalization range.

    Every anchor (stride ANCHOR_STRIDE) of every clip is one sample. The counter
    of an origin has the keys "samples" (all samples), "out" (samples with at
    least one violated channel) and one key per channel in CHANNELS ("x", "y",
    "heading") counting the samples that violate that channel.

    :param rows: index rows of the clips to count
    :param label_root: folder carla_szenarien_labels
    :return: dict mapping origin to its Counter
    """
    stats: dict[str, Counter] = {}

    for row in rows:
        counter = stats.setdefault(row["origin"], Counter())
        ego = load_ego(ego_path(label_root, row))

        for t in list_anchors(len(ego["x"]), ANCHOR_STRIDE):
            _, future = build_poses(ego, t)
            channels = out_of_range_channels(future)

            counter["samples"] += 1
            counter["out"] += bool(channels)    # a sample counts once, however many channels fail
            counter.update(channels)            # +1 for each violated channel

    return stats
