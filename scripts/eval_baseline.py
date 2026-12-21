"""Open-loop baseline: the released planner (no fine-tuning) on validation samples (Slurm job only).

Takes every --step-th validation sample, runs the frozen VLM and the planner, and
prints ADE / FDE / heading error (mean, median, p95) for all samples and for the
samples whose true future lies inside the planner's output range. The same
samples are also scored with two trivial predictors without any model:
"stand still" and "constant velocity" (speed from the last 0.5 s of history).

Usage (inside a Slurm job, from the project root):
    python3 -m scripts.eval_baseline --video-root ... --label-root ... \
        --vlm-checkpoint ... --planner-checkpoint ... --output-dir /data/$USER/runs/recogdrive-ft/baseline-$SLURM_JOB_ID
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from recogdrive_ft.collate import collate
from recogdrive_ft.dataset import (
    POSE_SPACING_STEPS,
    SPLIT_SEED,
    VAL_FRACTION,
    read_index,
    select_available,
    split_by_group,
)
from recogdrive_ft.driving_dataset import DrivingDataset
from recogdrive_ft.evaluate import evaluate, summarize
from recogdrive_ft.image_dataset import ImageDataset
from recogdrive_ft.metrics import ade, fde, heading_error
from recogdrive_ft.planner import load_planner
from recogdrive_ft.vlm import FrozenVlm

POSE_SPACING_S = POSE_SPACING_STEPS / 10     # 10 Hz clips
HORIZON = 8


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--vlm-checkpoint", type=Path, required=True, help="folder ReCogDrive-VLM-2B")
    parser.add_argument("--planner-checkpoint", type=Path, required=True, help="the planner .ckpt file")
    parser.add_argument("--output-dir", type=Path, required=True, help="created if missing")
    parser.add_argument("--step", type=int, default=50, help="use every step-th validation sample")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="seed of the diffusion sampling noise")
    return parser.parse_args()


def trivial_baselines(dataset: DrivingDataset, indices: range) -> dict[str, dict[str, torch.Tensor]]:
    """
    Score "stand still" and "constant velocity" on the given samples (no images, no model).

    Constant velocity: speed = distance from the pose 0.5 s ago to the current pose,
    divided by 0.5 s; the car then drives straight along its own x axis with that
    speed and heading 0.

    :param dataset: DrivingDataset (without images)
    :param indices: which samples of the dataset to use, in the same order as the model run
    :return: {"stand_still": metrics, "constant_velocity": metrics}, each as returned by
             evaluate (keys ade, fde, heading; in_range is added by the caller)
    """
    history = torch.tensor([dataset[i]["history"] for i in indices], dtype=torch.float32)   # (N, 4, 3)
    future = torch.tensor([dataset[i]["future"] for i in indices], dtype=torch.float32)     # (N, 8, 3)
    speed = history[:, -2, :2].norm(dim=-1) / POSE_SPACING_S                                 # (N,)

    steps = torch.arange(1, HORIZON + 1, dtype=torch.float32) * POSE_SPACING_S               # (8,)
    constant_velocity = torch.zeros_like(future)
    constant_velocity[:, :, 0] = speed[:, None] * steps[None, :]
    stand_still = torch.zeros_like(future)

    return {
        name: {"ade": ade(pred, future), "fde": fde(pred, future), "heading": heading_error(pred, future)}
        for name, pred in (("stand_still", stand_still), ("constant_velocity", constant_velocity))
    }


def print_table(name: str, metrics: dict[str, torch.Tensor], in_range: torch.Tensor) -> dict:
    """Print mean / median / p95 of ade, fde, heading for all samples and for in-range samples; return them."""
    report = {}
    for subset_name, mask in (("all", torch.ones_like(in_range)), ("in range", in_range)):
        if mask.sum() == 0:
            print(f"{name:18s} {subset_name:9s} no samples")
            continue
        report[subset_name] = {}
        for metric in ("ade", "fde", "heading"):
            stats = summarize(metrics[metric][mask])
            report[subset_name][metric] = stats
        s = report[subset_name]
        print(f"{name:18s} {subset_name:9s} n={int(mask.sum()):5d} | "
              f"ADE {s['ade']['mean']:.2f}/{s['ade']['median']:.2f}/{s['ade']['p95']:.2f} m | "
              f"FDE {s['fde']['mean']:.2f}/{s['fde']['median']:.2f}/{s['fde']['p95']:.2f} m | "
              f"heading {s['heading']['mean']:.3f}/{s['heading']['median']:.3f}/{s['heading']['p95']:.3f} rad")
    return report


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    _, val_rows = split_by_group(select_available(read_index(args.video_root)), VAL_FRACTION, SPLIT_SEED)
    base = DrivingDataset(val_rows, args.label_root)
    indices = range(0, len(base), args.step)
    print(f"validation samples: {len(base)}, using every {args.step}th -> {len(indices)}")

    dataset = Subset(ImageDataset(base, args.video_root), indices)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate)

    start = time.perf_counter()
    vlm = FrozenVlm(args.vlm_checkpoint)
    planner = load_planner(args.planner_checkpoint, device="cuda")
    planner.eval()
    print(f"loaded VLM and planner in {time.perf_counter() - start:.1f} s")

    start = time.perf_counter()
    model = evaluate(vlm, planner, loader, "cuda")
    elapsed = time.perf_counter() - start
    print(f"evaluated {len(indices)} samples in {elapsed:.1f} s ({elapsed / len(indices):.3f} s per sample)")
    print("format: mean/median/p95")

    trivial = trivial_baselines(base, indices)
    report = {"num_samples": len(indices), "step": args.step, "seed": args.seed}
    report["planner"] = print_table("released planner", model, model["in_range"])
    for name, metrics in trivial.items():
        report[name] = print_table(name, metrics, model["in_range"])

    torch.save({"model": model, "trivial": trivial, "indices": list(indices)}, args.output_dir / "per_sample.pt")
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"saved to {args.output_dir}")


if __name__ == "__main__":
    main()
