r"""
Put the trained AUGUstus weights back into a complete checkpoint folder.

Training saves only the weights it changed. Inference needs the folder layout of
checkpoints/SFT: config, tokenizer files and one model.safetensors with all
weights. This script copies that folder and replaces the trained tensors. An
existing output folder is never overwritten.

Reads and writes about 6 GB, so run it in a Slurm job (no GPU needed):
    python3 -m scripts.export_augustus --model /bulk/users/$USER/models/augustus \
        --trained-checkpoint .../best.pt --output .../checkpoint-best
"""
import argparse
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WEIGHTS = "model.safetensors"


def merge_weights(
    base: dict[str, torch.Tensor], trained: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], int]:
    """
    Replace the trained tensors in the full set of weights.

    The trained tensors are converted to the data type of the tensor they replace.
    Neither input is modified.

    :param base: all weights of the original checkpoint
    :param trained: the trained weights, a subset of base
    :return: all weights, and the number of values that differ from base
    :raises ValueError: if a trained tensor is unknown or has another shape
    """
    merged = dict(base)
    changed = 0
    for name, tensor in trained.items():
        if name not in base:
            raise ValueError(f"unknown tensor {name}")
        original = base[name]
        if tensor.shape != original.shape:
            raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {tuple(original.shape)}")
        converted = tensor.to(original.dtype)
        changed += int((converted != original).sum())
        merged[name] = converted
    return merged, changed


def export_checkpoint(model: Path, trained_checkpoint: Path, output: Path) -> tuple[int, int]:
    """
    Write a checkpoint folder with the weights of a training run.

    :param model: copied AUGUstus folder with checkpoints/SFT
    :param trained_checkpoint: best.pt or last.pt of a run
    :param output: target folder, must not exist
    :return: training steps of the weights, and the number of values that changed
    :raises FileExistsError: if output already exists
    """
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    source = model / "checkpoints/SFT"
    checkpoint = torch.load(trained_checkpoint, map_location="cpu", weights_only=True)
    with safe_open(source / WEIGHTS, framework="pt") as file:
        metadata = file.metadata()
        base = {name: file.get_tensor(name) for name in file.keys()}
    merged, changed = merge_weights(base, checkpoint["model"])

    # build next to the target, so a failed run leaves no half written checkpoint
    helper = output.with_name(output.name + ".tmp")
    shutil.copytree(source, helper, ignore=shutil.ignore_patterns(WEIGHTS), copy_function=shutil.copyfile)
    save_file(merged, helper / WEIGHTS, metadata=metadata)
    helper.rename(output)
    return checkpoint["step"], changed


def main() -> None:
    """Parse the arguments and export the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="copied AUGUstus folder")
    parser.add_argument("--trained-checkpoint", type=Path, required=True, help="best.pt or last.pt of a run")
    parser.add_argument("--output", type=Path, required=True, help="checkpoint folder to create")
    args = parser.parse_args()

    step, changed = export_checkpoint(args.model, args.trained_checkpoint, args.output)
    print(f"exported the weights after {step} steps to {args.output}, {changed / 1e6:.2f} M values changed")


if __name__ == "__main__":
    main()
