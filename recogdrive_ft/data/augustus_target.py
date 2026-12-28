"""
Training target of AUGUstus: the future poses of one sample.

AUGUstus expects absolute poses (x, y, heading) in the ego frame, 8 steps of 0.5 s, in
metres and radians. The model normalises them itself (model_qwen3p5.normalize_actions),
so the data pipeline passes them on unscaled. normalize_actions here repeats that
formula to check how our data fits the value range of the checkpoint.
"""
import numpy as np

from recogdrive_ft.data.dataset import EgoColumns, build_poses


def build_actions(ego: EgoColumns, t: int) -> np.ndarray:
    """
    Return the future poses of anchor step t as an array.

    :param ego: columns as returned by load_ego
    :param t: anchor step, must be valid
    :return: float32 array (8, 3) with x, y and heading per future step
    """
    _, future = build_poses(ego, t)
    return np.array(future, dtype=np.float32)


def normalize_actions(actions: np.ndarray, q01: list[float], q99: list[float]) -> np.ndarray:
    """
    Scale each column so that q01 becomes -1 and q99 becomes +1, as the model does.

    :param actions: array (8, 3)
    :param q01: lower bound of x, y and heading (action_norm_stats.json)
    :param q99: upper bound of x, y and heading
    :return: array (8, 3); values outside [-1, 1] lie outside the bounds
    """
    return (actions - q01) / (np.array(q99) - np.array(q01) + 1e-6) * 2 - 1
