"""Restore a training run from a checkpoint written by save_checkpoint."""

from pathlib import Path

import torch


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
