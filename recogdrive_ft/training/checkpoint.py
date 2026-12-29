"""Save and restore a training run of the diffusion planner."""

import os
from pathlib import Path

import torch


def save_checkpoint(path: Path, planner: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int) -> None:
    """
    Save everything that is needed to continue the training later.

    :param path: target file, e.g. <output_dir>/last.pt
    :param planner: planner to save
    :param optimizer: optimizer to save
    :param step: number of training steps done so far
    """
    result = {"planner": planner.state_dict(), "optimizer": optimizer.state_dict(), "step": step}
    helper = path.with_suffix(".tmp")

    torch.save(result, helper)
    os.replace(helper, path)


def load_checkpoint(path: Path, planner: torch.nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """
    Restore planner and optimizer in place from a file written by save_checkpoint.

    Checkpoints written on a GPU also load on machines without one.

    :return: number of training steps done when the file was written
    :raises FileNotFoundError: if there is no file at path
    """
    checkpoint = torch.load(path, 'cpu')

    planner.load_state_dict(checkpoint["planner"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    return checkpoint["step"]
