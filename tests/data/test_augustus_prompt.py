"""Tests for recogdrive_ft.data.augustus_prompt."""
import math

from recogdrive_ft.data import augustus_prompt


def path(points: list[tuple[float, float]], yaw: float = 0.0) -> dict:
    """Ego columns for a drive through the given points, heading yaw at every step."""
    n = len(points)
    return {
        "x": [p[0] for p in points], "y": [p[1] for p in points], "yaw": [yaw] * n,
        "speed": [7.7] * n, "accel": [-0.5] * n, "yaw_rate": [-0.21] * n,
    }


def straight(n: int) -> list[tuple[float, float]]:
    return [(float(i), 0.0) for i in range(n)]


def test_straight_path_goes_forward() -> None:
    assert augustus_prompt.command_from_path(path(straight(40)), 0) == "GO FORWARD"


def test_turns_to_both_sides() -> None:
    for side, command in ((1.0, "TURN LEFT"), (-1.0, "TURN RIGHT")):
        points = straight(6) + [(5.0, side * i) for i in range(1, 30)]

        assert augustus_prompt.command_from_path(path(points), 0) == command


def test_command_is_relative_to_the_heading() -> None:
    points = [(0.0, float(i)) for i in range(40)]

    assert augustus_prompt.command_from_path(path(points, yaw=math.pi / 2), 0) == "GO FORWARD"


def test_turn_after_twenty_metres_is_ignored() -> None:
    points = straight(26) + [(25.0, float(i)) for i in range(1, 20)]

    assert augustus_prompt.command_from_path(path(points), 0) == "GO FORWARD"


def test_short_path_uses_the_last_step() -> None:
    points = [(0.0, 0.0), (3.0, 0.0), (5.0, 4.0)]

    assert augustus_prompt.command_from_path(path(points), 0) == "TURN LEFT"


def test_state_text() -> None:
    text = augustus_prompt.format_state(path(straight(3)), 1)

    assert text == "vx: 7.70 m/s, vy: 0.00 m/s, ax: -0.50 m/s², ay: -1.62 m/s²"


def test_history_text_is_rounded_without_negative_zero() -> None:
    history = [(-5.2041, 0.0149, -0.001), (0.0, 0.0, 0.0)]

    assert augustus_prompt.format_history(history) == "[[-5.2, 0.01, 0.0], [0.0, 0.0, 0.0]]"


def test_prompt_fills_all_fields() -> None:
    ego = path(straight(80))

    prompt = augustus_prompt.build_prompt(
        "{driving_command}|{ego_dynamic_state}|{historical_x_y_angle}", ego, 20,
    )

    command, state, history = prompt.split("|")
    assert command == "GO FORWARD"
    assert state.startswith("vx: 7.70 m/s")
    assert history == "[[-15.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [0.0, 0.0, 0.0]]"
