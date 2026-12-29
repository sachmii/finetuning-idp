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
    Driving command, judged by where the vehicle is 20 m further along its path.

    More than 2 m to the side counts as a turn. Near the end of a clip the last step
    is used instead.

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
    Velocity and acceleration at step t, written as in the training data, e.g.
    "vx: 1.00 m/s, vy: 0.00 m/s, ax: 0.50 m/s², ay: -0.20 m/s²".
    """
    vx, vy = ego_velocity(ego, t)
    ax, ay = ego_acceleration(ego, t)
    return f"vx: {vx:.2f} m/s, vy: {vy:.2f} m/s, ax: {ax:.2f} m/s², ay: {ay:.2f} m/s²"


def format_history(history: list[Pose]) -> str:
    """
    History poses as text, e.g. "[[-5.2, 0.01, 0.0], [0.0, 0.0, 0.0]]".

    Adding 0.0 turns a rounded -0.0 into 0.0.
    """
    return str([[round(value, 2) + 0.0 for value in row] for row in history])


def build_prompt(template: str, ego: EgoColumns, t: int) -> str:
    """
    Complete prompt for step t, filled into the text of prompts/default.txt.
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
