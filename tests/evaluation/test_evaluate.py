import pytest
import torch

from recogdrive_ft.evaluation.evaluate import build_planner_inputs, evaluate, summarize


class StubVlm:
    """Returns bfloat16 hidden states like the real VLM and records what it was called with."""

    def __init__(self):
        self.calls = []

    def encode(self, pixel_values, questions):
        assert isinstance(pixel_values, list)
        assert len(pixel_values) == len(questions)
        self.calls.append((len(pixel_values), list(questions)))
        return torch.zeros(len(pixel_values), 5, 7, dtype=torch.bfloat16), None


class StubPlanner(torch.nn.Module):
    """Predicts a constant trajectory; fails if the inputs have the wrong dtype or width."""

    def __init__(self, pred_x=0.0, dtype=torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=dtype))
        self.pred_x = pred_x
        self.seen = []

    def get_action(self, vl_features, action_input):
        assert vl_features.dtype == self.weight.dtype
        assert action_input["state"].shape[1] == 20
        assert action_input["his_traj"].shape[1] == 12
        assert action_input["status_feature"].shape[1] == 8
        self.seen.append(action_input["state"].clone())
        pred = torch.zeros(vl_features.shape[0], 8, 3)
        pred[:, :, 0] = self.pred_x
        return {"pred_traj": pred}


def make_batch(future_x, out_of_range=None, status_value=1.0):
    n = len(future_x)
    future = torch.zeros(n, 8, 3)
    future[:, :, 0] = torch.tensor(future_x)[:, None]
    mask = torch.zeros(n, 8, dtype=torch.bool)
    if out_of_range is not None:
        for sample, waypoint in out_of_range:
            mask[sample, waypoint] = True
    return {
        "history": torch.arange(n * 12, dtype=torch.float32).view(n, 4, 3),
        "status": torch.full((n, 8), status_value),
        "future": future,
        "pixel_values": torch.zeros(n, 2, 3, 4, 4),
        "question": [f"q{i}" for i in range(n)],
        "future_out_of_range": mask,
    }


# ---------------------------------------------------------------- build_planner_inputs

def test_inputs_shapes_and_dtype():
    out = build_planner_inputs(make_batch([0.0, 0.0]), torch.float64, "cpu")
    assert out["state"].shape == (2, 20)
    assert out["his_traj"].shape == (2, 12)
    assert out["status_feature"].shape == (2, 8)
    for key in ("state", "his_traj", "status_feature"):
        assert out[key].dtype == torch.float64


def test_inputs_state_is_status_then_history():
    batch = make_batch([0.0, 0.0])
    out = build_planner_inputs(batch, torch.float32, "cpu")
    assert torch.equal(out["state"][:, :8], batch["status"])
    assert torch.equal(out["state"][:, 8:], batch["history"].flatten(start_dim=1))


def test_inputs_history_is_flattened_per_sample():
    batch = make_batch([0.0, 0.0])
    out = build_planner_inputs(batch, torch.float32, "cpu")
    # sample 1: poses 12..23 in row-major order
    assert out["his_traj"][1].tolist() == [float(v) for v in range(12, 24)]


def test_inputs_are_moved_to_the_device_for_every_entry():
    out = build_planner_inputs(make_batch([0.0]), torch.float32, "meta")
    for key in ("state", "his_traj", "status_feature"):
        assert out[key].device.type == "meta"


def test_inputs_do_not_contain_an_action():
    out = build_planner_inputs(make_batch([0.0]), torch.float32, "cpu")
    assert "action" not in out


# ---------------------------------------------------------------- evaluate

def test_evaluate_values_and_sample_order_across_batches():
    loader = [make_batch([1.0, 3.0]), make_batch([5.0])]
    result = evaluate(StubVlm(), StubPlanner(pred_x=0.0), loader, "cpu")
    assert result["ade"].tolist() == [1.0, 3.0, 5.0]
    assert result["fde"].tolist() == [1.0, 3.0, 5.0]
    assert result["heading"].tolist() == [0.0, 0.0, 0.0]


def test_evaluate_returns_exactly_the_four_keys_as_1d_cpu_tensors():
    result = evaluate(StubVlm(), StubPlanner(), [make_batch([1.0, 2.0])], "cpu")
    assert set(result) == {"ade", "fde", "heading", "in_range"}
    for value in result.values():
        assert value.shape == (2,)
        assert value.device.type == "cpu"
    assert result["in_range"].dtype == torch.bool


def test_evaluate_in_range_flag_is_false_if_any_waypoint_is_out():
    batch = make_batch([1.0, 2.0, 3.0], out_of_range=[(1, 7), (2, 0), (2, 5)])
    result = evaluate(StubVlm(), StubPlanner(), [batch], "cpu")
    assert result["in_range"].tolist() == [True, False, False]


def test_evaluate_passes_questions_and_pixel_lists_to_the_vlm():
    vlm = StubVlm()
    evaluate(vlm, StubPlanner(), [make_batch([0.0, 0.0]), make_batch([0.0])], "cpu")
    assert vlm.calls == [(2, ["q0", "q1"]), (1, ["q0"])]


def test_evaluate_uses_the_planner_dtype():
    # float64 planner: the StubPlanner asserts that hidden states arrive as float64
    result = evaluate(StubVlm(), StubPlanner(dtype=torch.float64), [make_batch([2.0])], "cpu")
    assert result["ade"].tolist() == [2.0]


def test_evaluate_feeds_status_before_history_to_the_planner():
    planner = StubPlanner()
    evaluate(StubVlm(), planner, [make_batch([0.0], status_value=7.0)], "cpu")
    state = planner.seen[0]
    assert state[0, :8].tolist() == [7.0] * 8
    assert state[0, 8:].tolist() == [float(v) for v in range(12)]


def test_evaluate_with_empty_loader_raises():
    # torch.cat of an empty list fails; callers must not pass an empty loader
    with pytest.raises(RuntimeError):
        evaluate(StubVlm(), StubPlanner(), [], "cpu")


# ---------------------------------------------------------------- summarize

def test_summarize_worked_example():
    result = summarize(torch.tensor([2.0, 4.0, 6.0, 100.0]))
    assert result["mean"] == pytest.approx(28.0)
    assert result["p95"] == pytest.approx(85.9, abs=1e-4)   # 6 + 0.85 * (100 - 6)


def test_summarize_median_is_robust_to_outlier():
    result = summarize(torch.tensor([2.0, 4.0, 6.0, 1000.0, 5.0]))
    assert result["median"] == 5.0
    assert result["mean"] > 100


def test_summarize_percentile_of_1_to_100():
    result = summarize(torch.arange(1.0, 101.0))
    assert result["mean"] == pytest.approx(50.5)
    assert result["p95"] == pytest.approx(95.05, abs=1e-4)


def test_summarize_single_value():
    result = summarize(torch.tensor([3.0]))
    assert result == {"mean": 3.0, "median": 3.0, "p95": 3.0}


def test_summarize_returns_python_floats():
    result = summarize(torch.tensor([1.0, 2.0]))
    assert set(result) == {"mean", "median", "p95"}
    assert all(type(v) is float for v in result.values())


def test_evaluate_ade_and_fde_differ_when_error_grows_over_time():
    batch = make_batch([0.0])
    batch["future"][0, :, 0] = torch.arange(8, dtype=torch.float32)   # errors 0, 1, ..., 7
    result = evaluate(StubVlm(), StubPlanner(pred_x=0.0), [batch], "cpu")
    assert result["ade"].tolist() == [3.5]
    assert result["fde"].tolist() == [7.0]
