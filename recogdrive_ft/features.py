"""Model inputs derived from ego.csv: navigation command and ego status vector.

Pose cutting and anchors live in dataset.py; this module builds the other
inputs that ReCogDrive's planner expects (see recogdrive_features.py upstream).

The status vector has STATUS_DIM = 8 entries, in this order:
    [0:4]  one-hot navigation command (left, straight, right, unknown)
    [4:6]  velocity     (v_x forward, v_y left)  in m/s
    [6:8]  acceleration (a_x forward, a_y left)  in m/s^2
All of it is expressed in the frame of the vehicle at the anchor (rear axle).
"""
from recogdrive_ft.dataset import EgoColumns, Pose

# --- Navigation command ------------------------------------------------------
# Indices into the one-hot vector, in the order of ReCogDrive's prompt
# (recogdrive_features.py: ['turn left', 'go straight', 'turn right']).
COMMAND_LEFT, COMMAND_STRAIGHT, COMMAND_RIGHT = 0, 1, 2
COMMAND_UNKNOWN = 3         # has a slot in the vector, but we never produce it
ONE_HOT_DIM = 4
LATERAL_THRESHOLD_M = 2.0   # first guess; measure the right value later

# --- Status vector layout ----------------------------------------------------
PLANAR_DIM = 2              # (x, y), for velocity and for acceleration
STATUS_DIM = ONE_HOT_DIM + 2 * PLANAR_DIM


# --- Step 1: command ---------------------------------------------------------

def derive_command(future: list[Pose], lateral_threshold: float) -> int:
    """
    Classify the future path into a navigation command from the lateral
    offset of its last pose.

    :param future: future poses in the anchor frame, nearest first
    :param lateral_threshold: minimum |y| of the last pose in metres for a turn
    :return: COMMAND_LEFT, COMMAND_STRAIGHT or COMMAND_RIGHT
    """
    last_y = future[-1][1]
    if last_y > lateral_threshold:
        return COMMAND_LEFT
    elif last_y < -lateral_threshold:
        return COMMAND_RIGHT
    return COMMAND_STRAIGHT


def command_one_hot(command: int) -> list[float]:
    """
    Turn a command index into the one-hot part of the status vector.

    :param command: COMMAND_LEFT, COMMAND_STRAIGHT or COMMAND_RIGHT
    :return: list of ONE_HOT_DIM floats with a single 1.0 at index command
    :raises ValueError: if command is not one of the three real commands
    """
    if command not in (COMMAND_LEFT, COMMAND_RIGHT, COMMAND_STRAIGHT):
        raise ValueError(f"Command {command} not valid")

    one_hot = [0.0] * ONE_HOT_DIM
    one_hot[command] = 1.0
    return one_hot


# --- Step 2: motion of the vehicle at step t ---------------------------------

def ego_velocity(ego: EgoColumns, t: int) -> tuple[float, float]:
    """
    Return the velocity (v_x, v_y) of the rear axle at step t in the vehicle frame.

    The speed column is the length of the velocity vector and is never negative
    (no reversing in the data), so v_x = speed. The sideways part v_y is set to 0:
    the rear axle is assumed not to slide. Measured on 150 random clips (moving
    steps only): the sideways speed derived from the positions is within
    +-0.16 m/s in 90 % of the steps, but above 0.5 m/s in 4.6 %.

    :param ego: dict of columns as returned by load_ego
    :param t: step index
    :return: (v_x, v_y) in m/s
    """
    return (ego["speed"][t], 0.0)


def ego_acceleration(ego: EgoColumns, t: int) -> tuple[float, float]:
    """
    Return the acceleration (a_x, a_y) of the rear axle at step t in the vehicle frame.

    a_x is the signed forward acceleration from ego.csv. a_y is the sideways
    acceleration of the circular path the car is driving: speed * yaw_rate.

    :param ego: dict of columns as returned by load_ego
    :param t: step index
    :return: (a_x, a_y) in m/s^2
    """
    return (ego["accel"][t], ego["speed"][t] * ego["yaw_rate"][t])


# --- Step 3: assemble --------------------------------------------------------

def build_status_feature(ego: EgoColumns, t: int, command: int) -> list[float]:
    """
    Return the STATUS_DIM-value ego status vector ReCogDrive expects for anchor step t.

    :param ego: dict of columns as returned by load_ego
    :param t: anchor step index (must be a valid anchor)
    :param command: navigation command index
    :return: one-hot command, then velocity, then acceleration (see module docstring)
    """
    one_hot = command_one_hot(command)
    ego_vel = ego_velocity(ego, t)
    ego_accel = ego_acceleration(ego, t)
    return one_hot + list(ego_vel) + list(ego_accel)
