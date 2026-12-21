"""Error metrics for predicted ego trajectories (meters and radians kept apart)."""
import torch


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """
    Wrap angles into the interval [-pi, pi].

    Two angles that differ by 2*pi describe the same direction, so the result
    must be the representative closest to zero.

    :param angle: tensor of angles in radians, any shape
    :return: tensor of the same shape with all values in [-pi, pi]
    """
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def position_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the Euclidean distance in meters between predicted and true waypoints.

    Only x and y are used; the heading (third column) is ignored here.

    :param pred: predicted waypoints (x, y, heading), shape (B, T, 3)
    :param target: true waypoints (x, y, heading), shape (B, T, 3)
    :return: distance per sample and waypoint in meters, shape (B, T)
    """
    pred_xy = pred[..., :2]
    target_xy = target[..., :2]
    return torch.linalg.norm(pred_xy - target_xy, dim=-1)


def ade(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the average displacement error: the position error averaged over all T waypoints.

    :param pred: predicted waypoints (x, y, heading), shape (B, T, 3)
    :param target: true waypoints (x, y, heading), shape (B, T, 3)
    :return: ADE per sample in meters, shape (B,)
    """
    return position_error(pred, target).mean(dim=-1)


def fde(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the final displacement error: the position error at the last waypoint only.

    :param pred: predicted waypoints (x, y, heading), shape (B, T, 3)
    :param target: true waypoints (x, y, heading), shape (B, T, 3)
    :return: FDE per sample in meters, shape (B,)
    """
    return position_error(pred, target)[:, -1]


def heading_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the absolute heading difference in radians, averaged over all T waypoints.

    The difference of two headings is wrapped into [-pi, pi] before taking the
    absolute value, so 3.1 rad and -3.0 rad are close to each other.

    :param pred: predicted waypoints (x, y, heading), shape (B, T, 3)
    :param target: true waypoints (x, y, heading), shape (B, T, 3)
    :return: mean absolute heading error per sample in radians, shape (B,)
    """
    pred_heading = pred[..., 2]
    target_heading = target[..., 2]
    return torch.abs(wrap_angle(pred_heading - target_heading)).mean(dim=-1)
