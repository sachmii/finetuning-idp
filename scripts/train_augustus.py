r"""
Fine-tune AUGUstus on the training split (Slurm job only).

Vision and language model stay frozen, the rest of the model is trained. The newest
state is written to <output-dir>/last.pt, the one with the lowest validation loss to
<output-dir>/best.pt and the arguments to <output-dir>/config.json. Both checkpoints
contain the trained weights only. At the end the time per step and the peak memory
are printed. Use --limit for a short measurement run.

With --resume, training continues from a last.pt of an interrupted run with the same
data arguments, epochs, batch size and learning rate.

Usage (inside a Slurm job, from the project root):
    python3 -m scripts.train_augustus --model ... --video-root ... --label-root ... \
        --output-dir ... [--limit 200] [--lm-weight 0] [--resume <run>/last.pt]
"""
import argparse
import json
import resource
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from recogdrive_ft.augustus import samples
from recogdrive_ft.augustus.checkpoint import load_checkpoint
from recogdrive_ft.augustus.model import load_model
from recogdrive_ft.augustus.train import train
from recogdrive_ft.data.dataset import (SPLIT_SEED, VAL_FRACTION, drop_broken, read_index, select_available,
                                        split_by_group)

DEVICE = "cuda"
RIG = "munich2drive_stage3"     # all clips of the training data were recorded with it
GPU_MEMORY_FRACTION = 0.45     # 44 of 96 shards, job 7428 measured a peak of 37.0 GiB
# optimizer and schedule of upstream's SFT config
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 100
MIN_LR = 1e-6


class TimedLoader:
    """Iterate over a loader and add up the time spent until it is used up."""

    def __init__(self, loader: DataLoader):
        self.loader = loader
        self.seconds = 0.0

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        start = time.perf_counter()
        yield from self.loader
        self.seconds += time.perf_counter() - start


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="copied AUGUstus folder")
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="created if missing")
    parser.add_argument("--limit", type=int, default=None, help="train on this many random samples only")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=500, help="steps between two checkpoints")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lm-weight", type=float, default=None,
                        help="weight of the text loss, 0 turns it off; default: the checkpoint's config")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-step", type=int, default=50, help="validate on every n-th validation sample")
    parser.add_argument("--val-every", type=int, default=None,
                        help="also validate every n training steps, not only after an epoch")
    parser.add_argument("--gpu-memory-fraction", type=float, default=GPU_MEMORY_FRACTION,
                        help="share of the GPU memory this process may use; the default fits the shards "
                             "of the job file on a 96 GB card")
    parser.add_argument("--resume", type=Path, default=None, help="last.pt of the run to continue")
    return parser.parse_args()


def main() -> None:
    """Build data, model and optimizer, train, and report time and memory."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2))
    torch.manual_seed(args.seed)

    start = time.perf_counter()
    if DEVICE == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    model = load_model(args.model, DEVICE)
    from model.dataset import TransfusionCollator               # upstream, importable after load_model
    from model.utils import get_cosine_schedule_with_warmup

    if args.lm_weight is not None:
        model.lambda_lm = args.lm_weight
    trainable = [p for p in model.parameters() if p.requires_grad]
    for parameter in trainable:          # small updates get lost in bfloat16 weights
        parameter.data = parameter.data.float()
    print(f"loaded the model in {time.perf_counter() - start:.1f} s, "
          f"trainable parameters: {sum(p.numel() for p in trainable) / 1e6:.1f} M, "
          f"text loss weight: {model.lambda_lm}")

    start = time.perf_counter()
    rows = select_available(read_index(args.video_root))
    train_rows, val_rows = split_by_group(rows, VAL_FRACTION, SPLIT_SEED)
    rig = json.loads((args.video_root / "rig.json").read_text())[RIG]["views"]
    template = (args.model / "source/AUGUstus_SFT/prompts/default.txt").read_text()
    dataset, val_base = (
        samples.AugustusDataset(drop_broken(part), args.video_root, args.label_root, rig, model.processor, template)
        for part in (train_rows, val_rows))
    total = len(dataset)
    if args.limit is not None:
        dataset = Subset(dataset, torch.randperm(total)[:args.limit].tolist())
    val_dataset = Subset(val_base, range(args.val_step // 2, len(val_base), args.val_step))
    collate = TransfusionCollator(model.processor, traj_token=8, action_dim=3)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        collate_fn=collate)
    val_loader = TimedLoader(DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                                        num_workers=args.num_workers, collate_fn=collate))
    print(f"indexed the data in {time.perf_counter() - start:.1f} s")
    print(f"training samples: {total}, using {len(dataset)} -> {len(loader)} steps per epoch")
    print(f"validation samples: {len(val_base)}, using {len(val_dataset)}")

    optimizer = torch.optim.AdamW(model.get_param_groups(WEIGHT_DECAY, base_lr=args.lr),
                                  lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    total_steps = len(loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, min(WARMUP_STEPS, total_steps // 10),
                                                total_steps, MIN_LR / args.lr)
    start_step = 0
    if args.resume is not None:
        start_step = load_checkpoint(args.resume, model, optimizer)
        for _ in range(start_step):         # the schedule only depends on the step number
            scheduler.step()
        torch.manual_seed(args.seed + start_step)     # not the sample order of epoch 1 again
        print(f"resumed from {args.resume} at step {start_step}, lr {optimizer.param_groups[0]['lr']:.2e}")
    if start_step >= total_steps:
        print(f"nothing left to train: {start_step} of {total_steps} steps done")
        return

    start = time.perf_counter()
    steps = train(model, loader, val_loader, optimizer, scheduler, DEVICE, args.output_dir,
                  args.epochs, args.save_every, val_seed=args.seed, start_step=start_step,
                  val_every=args.val_every)
    elapsed = time.perf_counter() - start - val_loader.seconds
    run_steps = steps - start_step
    run_samples = run_steps * args.batch_size

    print(f"trained {run_steps} steps in {elapsed:.1f} s: {elapsed / run_steps:.3f} s per step "
          f"(without validation, with saving)")
    print(f"extrapolated time for one full epoch: {elapsed / run_samples * total / 3600:.1f} h")
    if DEVICE == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print(f"peak RAM of the main process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB")
    print(f"checkpoints: {args.output_dir / 'last.pt'} and {args.output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
