"""Loss functions for fine-tuning the diffusion planner."""

import torch
import torch.nn.functional as F


def masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the mean squared error over the valid waypoints.

    Average the squared error over all values of the valid waypoints only.
    You can assume that at least one waypoint is valid.

    :param pred: predicted values (B, T, C)
    :param target: target values (B, T, C)
    :param valid: bool tensor (B, T), True means the waypoint counts
    :return: scalar tensor
    """
    squared_error = F.mse_loss(pred, target, reduction='none')
    masked_error = squared_error * valid.unsqueeze(-1)
    return masked_error.sum() / (valid.sum() * pred.shape[-1])
