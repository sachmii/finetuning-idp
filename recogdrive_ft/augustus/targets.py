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
    Eight future poses of step t as a float32 array (8, 3): x, y, heading.
    """
    _, future = build_poses(ego, t)
    return np.array(future, dtype=np.float32)


def normalize_actions(actions: np.ndarray, q01: list[float], q99: list[float]) -> np.ndarray:
    """
    Map q01 to -1 and q99 to +1 in each column, like the model does internally.

    Results outside [-1, 1] are outside the value range of the checkpoint.
    """
    return (actions - q01) / (np.array(q99) - np.array(q01) + 1e-6) * 2 - 1
