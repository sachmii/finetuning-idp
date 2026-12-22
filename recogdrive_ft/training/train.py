"""Supervised fine-tuning of the diffusion planner with a frozen VLM."""

from typing import Any

import torch

from recogdrive_ft.evaluation.evaluate import build_planner_inputs
from recogdrive_ft.training.planner_loss import planner_training_loss


def train_step(
    vlm: Any,
    planner: torch.nn.Module,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """
    Update the planner weights once, using one batch.

    Encode the images with the frozen VLM, compute the masked planner loss against
    the true future, and take one optimizer step. Only gradients of this batch may
    be used.

    You can assume that the planner is in training mode and that the optimizer
    holds its parameters.

    :param vlm: frozen backbone with encode(pixel_values, questions)
    :param planner: diffusion planner to train
    :param batch: one batch as built by collate
    :param optimizer: optimizer of the planner parameters
    :param device: device of the planner
    :return: the loss of this batch as a float, computed before the update
    """
    ...
