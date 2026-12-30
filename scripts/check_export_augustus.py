"""
Check that the evaluation framework loads an exported AUGUstus checkpoint folder.

The original and the exported folder are loaded one after the other with the
framework's AugustusSession, which checks the configuration and that all weight names
match. Each then predicts trajectories for the same validation samples. The distances
show that the exported weights change the output; a few samples are no evaluation.

The inputs are built like in training, because AugustusSession.predict expects a
record of the framework.

Usage (inside a Slurm job, from the project root):
    python3 -m scripts.check_export_augustus --model ... --exported .../checkpoint-best \
        --video-root ... --label-root ...
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from recogdrive_ft.augustus import samples
from recogdrive_ft.data.dataset import (SPLIT_SEED, VAL_FRACTION, drop_broken, read_index, select_available,
                                        split_by_group)

RIG = "munich2drive_stage3"
GPU_MEMORY_FRACTION = 20 / 96      # the shards of the job file
INPUT_NAMES = ("input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw")


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="copied AUGUstus folder")
    parser.add_argument("--exported", type=Path, required=True, help="folder written by export_augustus")
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    return parser.parse_args()


def predict(args: argparse.Namespace, checkpoint: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load one checkpoint folder with the framework and predict the validation samples.

    :return: predicted and recorded trajectories, both (samples, 8, 3)
    """
    from vla_eval.models.augustus.inference import AugustusSession

    session = AugustusSession(args.model / "source", args.model / "backbone", checkpoint)
    from model.dataset import TransfusionCollator      # importable after the session

    rows = select_available(read_index(args.video_root))
    _, val_rows = split_by_group(rows, VAL_FRACTION, SPLIT_SEED)
    rig = json.loads((args.video_root / "rig.json").read_text())[RIG]["views"]
    data = samples.AugustusDataset(drop_broken(val_rows), args.video_root, args.label_root, rig,
                                   session.processor, session.prompt_template)
    collate = TransfusionCollator(session.processor, traj_token=8, action_dim=3)

    predicted, recorded = [], []
    step = len(data) // args.samples
    for i in range(args.samples):
        sample = data[step // 2 + i * step]
        recorded.append(sample["actions"].numpy())     # read first, the collator removes it
        batch = collate([sample])
        inputs = {name: batch[name].cuda() for name in INPUT_NAMES}
        torch.manual_seed(session.seed)                # same noise for both checkpoints
        with torch.inference_mode():
            trajectory, _ = session.model.generate_trajectory(**inputs, cfg_scale=1.0, generate_cot=False)
        points = trajectory[0].float().cpu().numpy()
        if points.shape != (8, 3) or not np.isfinite(points).all():
            raise ValueError(f"unexpected trajectory with shape {points.shape}")
        predicted.append(points)
    return np.stack(predicted), np.stack(recorded)


def mean_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Mean distance in metres between the positions of two sets of trajectories."""
    return float(np.linalg.norm(first[..., :2] - second[..., :2], axis=-1).mean())


def main() -> None:
    """Predict with both checkpoints and print the distances."""
    args = parse_args()
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)

    results = {}
    for name, checkpoint in (("original", args.model / "checkpoints/SFT"), ("exported", args.exported)):
        results[name], recorded = predict(args, checkpoint)
        print(f"{name}: loaded by the framework, mean distance to the recorded path "
              f"{mean_distance(results[name], recorded):.3f} m on {args.samples} samples", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    print(f"mean distance between original and exported: "
          f"{mean_distance(results['original'], results['exported']):.3f} m")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
