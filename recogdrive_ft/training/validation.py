"""Validation loss of the planner, used to choose the best checkpoint."""
from typing import Any

import torch
from torch.utils.data import DataLoader

from recogdrive_ft.evaluation.evaluate import build_planner_inputs
from recogdrive_ft.training.planner_loss import planner_training_loss


def validation_loss(
    vlm: Any,
    planner: torch.nn.Module,
    loader: DataLoader,
    device: str,
    seed: int,
) -> float:
    """
    Compute the mean planner loss over all valid waypoints of the loader.

    Every valid waypoint counts equally. Noise and diffusion time steps depend
    only on seed, so equal weights and data give an equal value. Do not change
    weights or gradients, and leave the planner mode and the random state as
    they were before the call.

    You can assume that every batch has at least one valid waypoint.

    :param vlm: frozen backbone with encode(pixel_values, questions)
    :param planner: diffusion planner
    :param loader: DataLoader that uses collate, without shuffling
    :param device: device of the planner
    :param seed: seed for noise and time steps
    :return: the loss as a float
    """
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        dtype = next(planner.parameters()).dtype

        was_training = planner.training
        planner.eval()

        total_loss = 0.0
        total_valid = 0

        for batch in loader:
            with torch.no_grad():
                hidden_states, _ = vlm.encode(list(batch["pixel_values"]), batch["question"])
                planner_inputs = build_planner_inputs(batch, dtype, device)
                planner_inputs["action"] = batch["future"].to(device=device, dtype=dtype)

                hidden_states = hidden_states.to(device=device, dtype=dtype)
                out_of_range = batch["future_out_of_range"].to(device)

                n_valid = (~out_of_range).sum().item()
                loss = planner_training_loss(planner, hidden_states, planner_inputs, out_of_range)
                total_valid += n_valid
                total_loss += loss.item() * n_valid

    planner.train(was_training)
    return total_loss / total_valid
