"""Error metrics for predicted ego trajectories (meters and radians kept apart)."""
import torch


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """
    Wrap angles into [-pi, pi].

    :param angle: angles in radians, any shape
    :return: equivalent angles of the same shape
    """
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def position_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the Euclidean distance between predicted and true waypoints.

    Only x and y are used.

    :param pred: predicted waypoints (x, y, heading), (B, T, 3)
    :param target: true waypoints, (B, T, 3)
    :return: distance in metres, (B, T)
    """
    pred_xy = pred[..., :2]
    target_xy = target[..., :2]
    return torch.linalg.norm(pred_xy - target_xy, dim=-1)


def ade(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the average displacement error over all waypoints.

    :param pred: predicted waypoints (B, T, 3)
    :param target: true waypoints (B, T, 3)
    :return: ADE per sample in metres, (B,)
    """
    return position_error(pred, target).mean(dim=-1)


def fde(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the final displacement error, the position error of the last waypoint.

    :param pred: predicted waypoints (B, T, 3)
    :param target: true waypoints (B, T, 3)
    :return: FDE per sample in metres, (B,)
    """
    return position_error(pred, target)[:, -1]


def heading_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the absolute heading error, averaged over all waypoints.

    The difference is wrapped first, so 3.1 rad and -3.0 rad are close.

    :param pred: predicted waypoints (B, T, 3)
    :param target: true waypoints (B, T, 3)
    :return: error per sample in radians, (B,)
    """
    pred_heading = pred[..., 2]
    target_heading = target[..., 2]
    return torch.abs(wrap_angle(pred_heading - target_heading)).mean(dim=-1)
