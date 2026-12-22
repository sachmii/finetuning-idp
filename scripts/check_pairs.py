"""Check that every selected clip has its front video and a complete ego.csv."""
import argparse
import sys
import csv
from collections import Counter
from pathlib import Path


def check_clip(row, video_root, label_root):
    """
    Check the files of one index row.

    :param row: one index row
    :param video_root: folder carla_szenarien
    :param label_root: folder carla_szenarien_labels
    :return: list of problem descriptions, empty if everything is fine
    """
    problems = []
    video = video_root / row["clip_dir"] / f"{row['stem']}_front.mp4"
    ego = label_root / row["clip_dir"] / f"{row['stem']}_ego.csv"

    if not video.exists():
        problems.append(f"Video is missing: {video}")
    if not ego.exists():
        problems.append(f"Ego is missing: {ego}")
    else:
        with ego.open() as file:
            reader = csv.reader(file)
            next(reader)
            row_count = sum(1 for _ in reader)

        if row_count != int(row["n_steps"]):
            problems.append(f"{ego.name}: {row_count} Zeilen, erwartet {row['n_steps']}")

    return problems


def read_index(video_root):
    """Read labels_index.csv into a list of rows."""
    path = video_root / "labels_index.csv"

    with path.open() as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    return rows


def select_rows(rows, origins, limit):
    """Return the first limit rows of the given origins (all of them if limit is None)."""
    return [r for r in rows if r["origin"] in origins][:limit]


def main():
    """Check the selected clips, print a summary per origin and exit with 1 on problems."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--origins", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    rows = read_index(args.video_root)
    selected = select_rows(rows, args.origins, args.limit)

    checked = Counter()
    with_problem = Counter()
    all_problems = []

    for row in selected:
        problems = check_clip(row, args.video_root, args.label_root)
        checked[row["origin"]] += 1

        if problems:
            all_problems.extend(problems)
            with_problem[row["origin"]] += 1

    for origin in sorted(checked):
        print(f"{origin}: {checked[origin]} geprueft, {with_problem[origin]} mit Problem")

    for problem in all_problems[:20]:
        print(problem)

    if all_problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
