r"""
Convert a training checkpoint into the format of the released planner .ckpt.

Training saves {"planner", "optimizer", "step"}. Upstream code and the evaluation
framework expect {"state_dict": {"agent.action_head.<name>": tensor}}. The
optimizer state is not exported. An existing output file is never overwritten.

Usage (light, CPU only, from the project root):
    python3 -m scripts.export_checkpoint --trained-checkpoint .../best.pt --output .../best.ckpt
"""
import argparse
import os
from pathlib import Path

import torch

from recogdrive_ft.model.planner import CHECKPOINT_PREFIX


def export_checkpoint(trained_checkpoint: Path, output: Path) -> int:
    """
    Write the planner weights of a training checkpoint in the released format.

    :param trained_checkpoint: file written by save_checkpoint
    :param output: target file, must not exist, its folder must exist
    :return: number of training steps of the exported weights
    :raises FileExistsError: if output already exists
    """
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    checkpoint = torch.load(trained_checkpoint, map_location="cpu", weights_only=True)
    state_dict = {CHECKPOINT_PREFIX + name: tensor for name, tensor in checkpoint["planner"].items()}

    helper = output.with_suffix(".tmp")
    torch.save({"state_dict": state_dict, "step": checkpoint["step"]}, helper)
    os.replace(helper, output)
    return checkpoint["step"]


def main() -> None:
    """Parse the arguments and export the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trained-checkpoint", type=Path, required=True, help="best.pt or last.pt of a run")
    parser.add_argument("--output", type=Path, required=True, help="the .ckpt file to write")
    args = parser.parse_args()
    step = export_checkpoint(args.trained_checkpoint, args.output)
    print(f"exported the weights after {step} steps to {args.output}")


if __name__ == "__main__":
    main()
