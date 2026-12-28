"""Loss functions for fine-tuning the diffusion planner."""

import torch
import torch.nn.functional as F


def masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """
    Mean squared error over the valid waypoints only.

    :param pred: (B, T, C)
    :param target: (B, T, C)
    :param valid: bool (B, T), True means the waypoint counts
    """
    squared_error = F.mse_loss(pred, target, reduction='none')
    masked_error = squared_error * valid.unsqueeze(-1)
    return masked_error.sum() / (valid.sum() * pred.shape[-1])
