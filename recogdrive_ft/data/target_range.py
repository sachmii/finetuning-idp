"""Check whether targets lie inside the planner's output range."""
from recogdrive_ft.data.dataset import Pose

# Bounds of the planner's norm_odo (recogdrive_diffusion_planner.py, line 890):
# value in [-a, -a + s] maps to [-1, 1] with  2 * (value + a) / s - 1.
X_MIN, X_MAX = -1.57, 65.17              # metres, a = 1.57,  s = 66.74
Y_MIN, Y_MAX = -19.68, 22.32             # metres, a = 19.68, s = 42
HEADING_MIN, HEADING_MAX = -1.67, 1.86   # radians, a = 1.67, s = 3.53

def out_of_range(future: list[Pose]) -> bool:
    """
    Check whether any future pose lies outside the output range.

    A value on a bound counts as inside.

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
    Find the channels in which at least one future pose is out of range.

    A value on a bound counts as inside.

    :param future: future poses in the anchor frame, nearest first
    :return: subset of CHANNELS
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
