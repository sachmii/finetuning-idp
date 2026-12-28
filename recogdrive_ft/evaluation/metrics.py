"""Error metrics for predicted ego trajectories (meters and radians kept apart)."""
import torch


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """
    Wrap angles in radians into [-pi, pi].
    """
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def position_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Distance in metres between predicted and true (x, y) per waypoint, (B, T).
    """
    pred_xy = pred[..., :2]
    target_xy = target[..., :2]
    return torch.linalg.norm(pred_xy - target_xy, dim=-1)


def ade(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Average displacement error per sample in metres, (B,). Inputs are (B, T, 3).
    """
    return position_error(pred, target).mean(dim=-1)


def fde(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Position error of the last waypoint per sample in metres, (B,).
    """
    return position_error(pred, target)[:, -1]


def heading_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Mean absolute heading error per sample in radians, (B,).

    The difference is wrapped first, so 3.1 rad and -3.0 rad are close.
    """
    pred_heading = pred[..., 2]
    target_heading = target[..., 2]
    return torch.abs(wrap_angle(pred_heading - target_heading)).mean(dim=-1)
