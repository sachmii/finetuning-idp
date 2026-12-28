"""
Text input of AUGUstus: driving command, ego state and pose history in the prompt.

The strings follow the training data of AUGUstus (AUGUstus_SFT, data_process step 4_1)
and its prompt template prompts/default.txt. One deviation: NAVSIM derives the command
from the route centerline, our clips have no route, so the driven path is used instead.
"""
import math

from recogdrive_ft.data.dataset import EgoColumns, Pose, build_poses, pose_at, to_ego_frame
from recogdrive_ft.data.features import ego_acceleration, ego_velocity

COMMAND_DISTANCE_M = 20.0   # NAVSIM rule, same values as in the evaluation framework
COMMAND_LATERAL_M = 2.0


def command_from_path(ego: EgoColumns, t: int) -> str:
    """
    Return the driving command from where the vehicle is after COMMAND_DISTANCE_M.

    Follow the driven path from step t and add up the distances between consecutive
    positions. Take the first step at which COMMAND_DISTANCE_M is reached, or the last
    step of the clip if it never is. Its sideways position in the ego frame of step t
    decides: more than COMMAND_LATERAL_M to the left or right is a turn.

    :param ego: columns as returned by load_ego
    :param t: anchor step
    :return: "TURN LEFT", "GO FORWARD" or "TURN RIGHT"
    """
    i = t
    distance = 0.0

    while distance < COMMAND_DISTANCE_M and i + 1 < len(ego["x"]):
        dx = ego["x"][i + 1] - ego["x"][i]
        dy = ego["y"][i + 1] - ego["y"][i]
        distance += math.hypot(dx, dy)
        i += 1

    _, y, _ = to_ego_frame(pose_at(ego, t), pose_at(ego, i))

    if y > COMMAND_LATERAL_M:
        return "TURN LEFT"
    elif y < -COMMAND_LATERAL_M:
        return "TURN RIGHT"
    return "GO FORWARD"

def format_state(ego: EgoColumns, t: int) -> str:
    """
    Describe velocity and acceleration at step t.

    Format: "vx: 1.00 m/s, vy: 0.00 m/s, ax: 0.50 m/s², ay: -0.20 m/s²".

    :param ego: columns as returned by load_ego
    :param t: anchor step
    :return: the text, all values with two decimals
    """
    vx, vy = ego_velocity(ego, t)
    ax, ay = ego_acceleration(ego, t)
    return f"vx: {vx:.2f} m/s, vy: {vy:.2f} m/s, ax: {ax:.2f} m/s², ay: {ay:.2f} m/s²"


def format_history(history: list[Pose]) -> str:
    """
    Write the history poses as a list of [x, y, heading] lists.

    Format: "[[-5.2, 0.01, 0.0], [0.0, 0.0, 0.0]]". Values are rounded to two
    decimals, and there is no "-0.0".

    :param history: (x, y, yaw) in the ego frame, oldest first
    :return: the text
    """
    return str([[round(value, 2) + 0.0 for value in row] for row in history])


def build_prompt(template: str, ego: EgoColumns, t: int) -> str:
    """
    Fill the prompt template for the sample at step t.

    The template has the fields {driving_command}, {ego_dynamic_state} and
    {historical_x_y_angle}.

    :param template: content of prompts/default.txt
    :param ego: columns as returned by load_ego
    :param t: anchor step, must be valid
    :return: the prompt
    """
    history, _ = build_poses(ego, t)
    command = command_from_path(ego, t)
    state = format_state(ego, t)
    history_formatted = format_history(history)

    return template.format(
        driving_command=command,
        ego_dynamic_state=state,
        historical_x_y_angle=history_formatted
    )
