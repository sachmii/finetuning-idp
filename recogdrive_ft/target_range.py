"""Check whether training targets lie inside the planner's normalization range."""
from recogdrive_ft.dataset import Pose

# Bounds of the planner's norm_odo (recogdrive_diffusion_planner.py, line 890):
# value in [-a, -a + s] maps to [-1, 1] with  2 * (value + a) / s - 1.
X_MIN, X_MAX = -1.57, 65.17              # metres, a = 1.57,  s = 66.74
Y_MIN, Y_MAX = -19.68, 22.32             # metres, a = 19.68, s = 42
HEADING_MIN, HEADING_MAX = -1.67, 1.86   # radians, a = 1.67, s = 3.53

def out_of_range(future: list[Pose]) -> bool:
    """
    Return True if any pose of the future path is outside the normalization range.

    A value exactly on a bound counts as inside.

    :param future: future poses in the anchor frame, nearest first
    :return: True if at least one x, y or heading is out of range
    """
    for x, y, heading in future:
        if not X_MIN <= x <= X_MAX:
            return True
        if not Y_MIN <= y <= Y_MAX:
            return True
        if not HEADING_MIN <= heading <= HEADING_MAX:
            return True
    return False 


CHANNELS = ("x", "y", "heading")


def out_of_range_channels(future: list[Pose]) -> set[str]:
    """
    Return the channels in which at least one pose of the future path is out of range.

    A value exactly on a bound counts as inside. This tells which part of the
    target is the problem, e.g. "x" for a fast straight drive, "heading" for a U-turn.

    :param future: future poses in the anchor frame, nearest first
    :return: subset of CHANNELS; an empty set if the whole path is inside
    """
    channels = set()
    for x, y, heading in future:
        if not X_MIN <= x <= X_MAX:
            channels.add("x")
        if not Y_MIN <= y <= Y_MAX:
            channels.add("y")
        if not HEADING_MIN <= heading <= HEADING_MAX:
            channels.add("heading")
    return channels
