r"""
Fine-tune the diffusion planner on the training split with a frozen VLM (Slurm job only).

The newest state is written to <output-dir>/last.pt, the state with the lowest
validation loss to <output-dir>/best.pt and the arguments to
<output-dir>/config.json. The validation uses every --val-step-th validation
sample, starting in the middle of a step, so that it does not reuse the samples of
scripts/eval_baseline.py. At the end the time per step and the peak memory are
printed. Use --limit for a short measurement run.

With --extra-video-root and --extra-label-root, all train-eligible samples of
--extra-origin from a second index are added to the training data. --limit and the
validation only concern the main data, so both stay the same as without them.

With --resume, training continues from a last.pt of an interrupted run with the
same data arguments, epochs, batch size and learning rate. The samples of the
interrupted epoch are reshuffled, so some of them are seen twice and some not at all.

Usage (inside a Slurm job, from the project root):
    python3 -m scripts.train_planner --video-root ... --label-root ... \
        --vlm-checkpoint ... --planner-checkpoint ... --output-dir ... [--limit 400]
        [--extra-video-root ... --extra-label-root ...] [--resume <run>/last.pt]
"""
import argparse
import json
import resource
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from recogdrive_ft.data.collate import collate
from recogdrive_ft.data.dataset import (SPLIT_SEED, VAL_FRACTION, drop_broken, read_index, select_available,
                                        split_by_group)
from recogdrive_ft.data.driving_dataset import DrivingDataset
from recogdrive_ft.data.image_dataset import ImageDataset
from recogdrive_ft.model.planner import load_planner
from recogdrive_ft.model.vlm import FrozenVlm
from recogdrive_ft.training.checkpoint import load_checkpoint
from recogdrive_ft.training.scheduler import build_scheduler
from recogdrive_ft.training.train import train

DEVICE = "cuda"
GPU_MEMORY_FRACTION = 0.55      # cap (about 52 GiB of 96): the card is shared with other jobs


class TimedLoader:
    """Iterate over a loader and add up the time spent until it is used up."""

    def __init__(self, loader: DataLoader):
        self.loader = loader
        self.seconds = 0.0

    def __iter__(self):
        start = time.perf_counter()
        yield from self.loader
        self.seconds += time.perf_counter() - start


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--vlm-checkpoint", type=Path, required=True, help="folder ReCogDrive-VLM-2B")
    parser.add_argument("--planner-checkpoint", type=Path, required=True, help="the released planner .ckpt file")
    parser.add_argument("--output-dir", type=Path, required=True, help="created if missing")
    parser.add_argument("--limit", type=int, default=None, help="train on this many random samples only")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=500, help="steps between two checkpoints")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-step", type=int, default=50, help="validate on every n-th validation sample")
    parser.add_argument("--extra-video-root", type=Path, default=None, help="video root of the additional data")
    parser.add_argument("--extra-label-root", type=Path, default=None, help="label root of the additional data")
    parser.add_argument("--extra-origin", default="carla_town05", help="only rows of this origin are added")
    parser.add_argument("--resume", type=Path, default=None, help="last.pt of the run to continue")
    args = parser.parse_args()
    if (args.extra_video_root is None) != (args.extra_label_root is None):
        parser.error("--extra-video-root and --extra-label-root must be given together")
    return args


def load_extra(video_root: Path, label_root: Path, origin: str) -> ImageDataset:
    """
    Build the additional training data: every train-eligible clip of one origin.

    :param video_root: folder with labels_index.csv and the videos
    :param label_root: folder with the ego.csv files
    :param origin: only rows with this origin are used
    :return: the dataset over all samples of these clips
    :raises ValueError: if no row matches
    """
    rows = [r for r in read_index(video_root) if r["origin"] == origin and r["train_eligible"] == "True"]
    if not rows:
        raise ValueError(f"no train-eligible clip of origin {origin} in {video_root}")
    return ImageDataset(DrivingDataset(rows, label_root), video_root)


def main() -> None:
    """Build data, models and optimizer, train, and report time and memory."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2))
    torch.manual_seed(args.seed)

    rows = select_available(read_index(args.video_root))
    train_rows, val_rows = split_by_group(rows, VAL_FRACTION, SPLIT_SEED)
    dataset = ImageDataset(DrivingDataset(drop_broken(train_rows), args.label_root), args.video_root)
    total = len(dataset)
    if args.limit is not None:
        dataset = Subset(dataset, torch.randperm(total)[:args.limit].tolist())
    if args.extra_video_root is not None:
        extra = load_extra(args.extra_video_root, args.extra_label_root, args.extra_origin)
        print(f"additional samples ({args.extra_origin}): {len(extra)}")
        total += len(extra)
        dataset = ConcatDataset([dataset, extra])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        collate_fn=collate)
    print(f"training samples: {total}, using {len(dataset)} -> {len(loader)} steps per epoch")
    val_base = ImageDataset(DrivingDataset(val_rows, args.label_root), args.video_root)
    val_dataset = Subset(val_base, range(args.val_step // 2, len(val_base), args.val_step))
    val_loader = TimedLoader(DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                                        num_workers=args.num_workers, collate_fn=collate))
    print(f"validation samples: {len(val_base)}, using {len(val_dataset)}")

    start = time.perf_counter()
    if DEVICE == "cuda":
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
    vlm = FrozenVlm(args.vlm_checkpoint, device=DEVICE)
    attention = vlm.model.config.llm_config._attn_implementation
    print(f"VLM attention: {attention}")
    config["vlm_attention"] = attention
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2))
    planner = load_planner(args.planner_checkpoint, device=DEVICE)
    # optimizer settings of the upstream supervised recipe
    optimizer = torch.optim.AdamW(planner.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.95))
    print(f"loaded VLM and planner in {time.perf_counter() - start:.1f} s")

    start = time.perf_counter()
    scheduler = build_scheduler(optimizer, total_steps=len(loader) * args.epochs, lr=args.lr)
    start_step = 0
    if args.resume is not None:
        start_step = load_checkpoint(args.resume, planner, optimizer)
        for _ in range(start_step):         # the schedule only depends on the step number
            scheduler.step()
        torch.manual_seed(args.seed + start_step)     # not the sample order of epoch 1 again
        print(f"resumed from {args.resume} at step {start_step}, lr {optimizer.param_groups[0]['lr']:.2e}")
    total_steps = len(loader) * args.epochs
    if start_step >= total_steps:
        print(f"nothing left to train: {start_step} of {total_steps} steps done")
        return
    steps = train(vlm, planner, loader, val_loader, optimizer, scheduler, DEVICE, args.output_dir,
                  args.epochs, args.save_every, val_seed=args.seed, start_step=start_step)
    elapsed = time.perf_counter() - start - val_loader.seconds
    run_steps = steps - start_step
    samples = run_steps * args.batch_size

    print(f"trained {run_steps} steps in {elapsed:.1f} s: {elapsed / run_steps:.3f} s per step, "
          f"{elapsed / samples:.3f} s per sample (without validation)")
    print(f"validation: {val_loader.seconds / (1 + args.epochs - start_step // len(loader)):.1f} s per run")     # one before training
    print(f"extrapolated time for one full epoch: {elapsed / samples * total / 3600:.1f} h")
    if DEVICE == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print(f"peak RAM of the main process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB")
    print(f"checkpoints: {args.output_dir / 'last.pt'} and {args.output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
