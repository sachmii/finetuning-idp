"""Tests for recogdrive_ft.data.augustus_target."""
import numpy as np

from recogdrive_ft.data import augustus_target


def straight_drive(n: int) -> dict:
    """Ego columns for a drive along +x with 1 m per step."""
    return {"x": [float(i) for i in range(n)], "y": [0.0] * n, "yaw": [0.0] * n}


def test_actions_are_the_eight_future_poses() -> None:
    actions = augustus_target.build_actions(straight_drive(80), 20)

    assert actions.shape == (8, 3)
    assert actions.dtype == np.float32
    assert actions[:, 0].tolist() == [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
    assert not actions[:, 1:].any()


def test_bounds_become_minus_one_and_one() -> None:
    actions = np.array([[0.0, -2.0, -1.0], [10.0, 2.0, 1.0], [5.0, 0.0, 0.0]])

    scaled = augustus_target.normalize_actions(actions, [0.0, -2.0, -1.0], [10.0, 2.0, 1.0])

    assert np.allclose(scaled, [[-1, -1, -1], [1, 1, 1], [0, 0, 0]], atol=1e-5)
