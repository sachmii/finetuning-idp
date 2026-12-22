"""
Navigation command and ego status vector, the planner inputs derived from ego.csv.

The status vector has STATUS_DIM = 8 entries in the vehicle frame (rear axle):
    [0:4]  one-hot command (left, straight, right, unknown)
    [4:6]  velocity     (v_x forward, v_y left) in m/s
    [6:8]  acceleration (a_x forward, a_y left) in m/s^2
"""
from recogdrive_ft.data.dataset import EgoColumns, Pose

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
    Derive the navigation command from the sideways offset of the last future pose.

    :param future: future poses in the anchor frame, nearest first
    :param lateral_threshold: minimum |y| in metres to count as a turn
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
    Encode a command as the one-hot part of the status vector.

    :param command: COMMAND_LEFT, COMMAND_STRAIGHT or COMMAND_RIGHT
    :return: ONE_HOT_DIM floats with a single 1.0 at index command
    :raises ValueError: if command is none of the three
    """
    if command not in (COMMAND_LEFT, COMMAND_RIGHT, COMMAND_STRAIGHT):
        raise ValueError(f"Command {command} not valid")

    one_hot = [0.0] * ONE_HOT_DIM
    one_hot[command] = 1.0
    return one_hot


# --- Step 2: motion of the vehicle at step t ---------------------------------

def ego_velocity(ego: EgoColumns, t: int) -> tuple[float, float]:
    """
    Return the velocity of the rear axle at step t in the vehicle frame.

    v_x is the speed (the data contains no reversing). v_y is set to 0, assuming the
    rear axle does not slide. On 150 random clips the sideways speed derived from the
    positions was within +-0.16 m/s in 90 % of the moving steps, but above 0.5 m/s
    in 4.6 %.

    :param ego: columns as returned by load_ego
    :param t: step index
    :return: (v_x, v_y) in m/s
    """
    return (ego["speed"][t], 0.0)


def ego_acceleration(ego: EgoColumns, t: int) -> tuple[float, float]:
    """
    Return the acceleration of the rear axle at step t in the vehicle frame.

    a_x is the signed acceleration from ego.csv. a_y is that of the driven circular
    path, speed * yaw_rate.

    :param ego: columns as returned by load_ego
    :param t: step index
    :return: (a_x, a_y) in m/s^2
    """
    return (ego["accel"][t], ego["speed"][t] * ego["yaw_rate"][t])


# --- Step 3: assemble --------------------------------------------------------

def build_status_feature(ego: EgoColumns, t: int, command: int) -> list[float]:
    """
    Build the status vector of anchor step t: command, velocity, acceleration.

    :param ego: columns as returned by load_ego
    :param t: anchor step, must be valid
    :param command: navigation command
    :return: STATUS_DIM floats
    """
    one_hot = command_one_hot(command)
    ego_vel = ego_velocity(ego, t)
    ego_accel = ego_acceleration(ego, t)
    return one_hot + list(ego_vel) + list(ego_accel)
