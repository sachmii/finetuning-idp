"""Count the samples outside the planner's output range, per origin."""
import random
from collections import Counter
from pathlib import Path

from recogdrive_ft.data.dataset import (
    ANCHOR_STRIDE,
    build_poses,
    ego_path,
    list_anchors,
    load_ego,
)
from recogdrive_ft.data.target_range import out_of_range_channels


def sample_clips(rows: list[dict], per_origin: int, seed: int) -> list[dict]:
    """
    Draw a reproducible random sample with the same number of clips from every origin.

    Only rows with train_eligible == "True" count. An origin with fewer clips
    contributes all of them, and no clip is drawn twice.

    :param rows: index rows
    :param per_origin: maximum number of clips per origin
    :param seed: seed of the random choice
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
    Count per origin the samples and how many of them leave the output range.

    :param rows: index rows of the clips to count
    :param label_root: folder carla_szenarien_labels
    :return: dict from origin to a Counter with "samples", "out" (at least one channel
             violated) and one count per channel in CHANNELS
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
