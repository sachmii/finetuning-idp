"""Print the train/val split of the usable CARLA clips and one example sample.

Usage:
    python3 -m scripts.split_report --video-root /bulk/users/$USER/carla_szenarien \
                            --label-root /bulk/users/$USER/carla_szenarien_labels

Light enough to run directly on ProArt: it reads labels_index.csv and one ego.csv.
"""
import argparse
from pathlib import Path

from recogdrive_ft.dataset import (
    ANCHOR_STRIDE,
    SPLIT_SEED,
    VAL_FRACTION,
    build_poses,
    count_samples,
    ego_path,
    list_anchors,
    load_ego,
    read_index,
    select_available,
    split_by_group,
    split_key,
)


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video-root", type=Path, required=True,
                        help="folder containing labels_index.csv")
    parser.add_argument("--label-root", type=Path, required=True,
                        help="folder carla_szenarien_labels")
    return parser.parse_args()


def print_split(train_rows: list[dict], val_rows: list[dict], n_eligible: int) -> None:
    """Print key, clip and sample counts of both parts and the val share."""
    samples = {}
    for name, part in (("train", train_rows), ("val", val_rows)):
        keys = {split_key(r) for r in part}
        samples[name] = count_samples(part)
        no_anchor = sum(1 for r in part if not list_anchors(int(r["n_steps"]), ANCHOR_STRIDE))
        print(f"{name}: {len(keys)} keys, {len(part)} clips, {samples[name]} samples, "
              f"{no_anchor} clips without anchors")

    print(f"val share: {len(val_rows) / n_eligible:.1%} of clips, "
          f"{samples['val'] / (samples['train'] + samples['val']):.1%} of samples")
    n_val_fahrt = sum(1 for r in val_rows if split_key(r).startswith("Fahrt_"))
    print(f"val clips from real-drive replays (Fahrt_*): {n_val_fahrt} of {len(val_rows)}")


def print_example(rows: list[dict], label_root: Path) -> None:
    """
    Load the first clip with at least one anchor and print its first sample.

    Also checks the data: n_steps in the index must equal the row count of ego.csv.
    """
    row = next(r for r in rows if list_anchors(int(r["n_steps"]), ANCHOR_STRIDE))
    ego = load_ego(ego_path(label_root, row))
    if len(ego["x"]) != int(row["n_steps"]):
        raise ValueError(f"{row['stem']}: index says {row['n_steps']} steps, ego.csv has {len(ego['x'])}")

    t = list_anchors(len(ego["x"]), ANCHOR_STRIDE)[0]
    history, future = build_poses(ego, t)
    print(f"example clip {row['stem']} at t={t}:")
    print(f"  history: {[tuple(round(v, 2) for v in p) for p in history]}")
    print(f"  future:  {[tuple(round(v, 2) for v in p) for p in future]}")


def main() -> None:
    """Split the usable clips, print the counts and one example sample."""
    args = parse_args()

    rows = read_index(args.video_root)
    usable = select_available(rows)
    n_eligible = sum(1 for r in usable if r["train_eligible"] == "True")
    print(f"index rows: {len(rows)}, usable origins: {len(usable)}, eligible: {n_eligible}")

    train_rows, val_rows = split_by_group(usable, VAL_FRACTION, SPLIT_SEED)
    print_split(train_rows, val_rows, n_eligible)
    print_example(train_rows, args.label_root)


if __name__ == "__main__":
    main()
