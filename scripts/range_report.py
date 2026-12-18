"""Print, per origin, how many samples leave the planner's normalization range.

Usage from the project root (a sample of clips, light enough for ProArt directly):
    python3 -m scripts.range_report --video-root /bulk/users/$USER/carla_szenarien \
                                    --label-root /bulk/users/$USER/carla_szenarien_labels \
                                    --per-origin 15

All eligible clips (about 8 400 ego.csv files): only as a Slurm job, and only with --all.
"""
import argparse
from collections import Counter
from pathlib import Path

from recogdrive_ft.dataset import read_index, select_available
from recogdrive_ft.range_stats import count_by_origin, sample_clips
from recogdrive_ft.target_range import CHANNELS


def print_report(stats: dict[str, Counter]) -> None:
    """Print one line per origin and a total line: sample count and shares in percent."""
    header = f"{'origin':<24}{'samples':>9}{'out':>8}" + "".join(f"{c:>9}" for c in CHANNELS)
    print(header)
    total = Counter()
    for origin in sorted(stats):
        total.update(stats[origin])
        print(format_line(origin, stats[origin]))
    print(format_line("TOTAL", total))


def format_line(name: str, counts: Counter) -> str:
    """Format one report line; shares are relative to the samples of that line."""
    samples = counts["samples"]
    shares = [counts[key] / samples if samples else 0.0 for key in ("out", *CHANNELS)]
    return f"{name:<24}{samples:>9}" + "".join(f"{s:>8.1%}" if i == 0 else f"{s:>9.1%}"
                                              for i, s in enumerate(shares))


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video-root", type=Path, required=True, help="folder containing labels_index.csv")
    parser.add_argument("--label-root", type=Path, required=True, help="folder carla_szenarien_labels")
    parser.add_argument("--seed", type=int, default=0, help="seed of the clip sample")
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--per-origin", type=int, help="clips per origin (sample)")
    size.add_argument("--all", action="store_true", help="all eligible clips (heavy: run via sbatch)")
    return parser.parse_args()


def main() -> None:
    """Count out-of-range samples per origin and print the report."""
    args = parse_args()
    rows = [r for r in select_available(read_index(args.video_root)) if r["train_eligible"] == "True"]
    if not args.all:
        rows = sample_clips(rows, args.per_origin, args.seed)
    print(f"clips: {len(rows)}")
    print_report(count_by_origin(rows, args.label_root))


if __name__ == "__main__":
    main()
