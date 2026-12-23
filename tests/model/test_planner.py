"""Tests for planner.py. They build a tiny planner (about 38 000 parameters) on the CPU."""
import pickle
from pathlib import Path

import pytest
import torch

from recogdrive_ft.model.planner import (
    CHECKPOINT_PREFIX,
    UPSTREAM_DIR,
    build_planner,
    import_upstream,
    load_planner_weights,
    load_trained_weights,
    make_config,
    read_checkpoint,
)

pytestmark = pytest.mark.skipif(not UPSTREAM_DIR.exists(), reason="upstream repository not found")


def tiny_planner(seed: int) -> torch.nn.Module:
    config = make_config()
    config.diffusion_model_cfg.update(num_heads=2, head_dim=8, num_layers=1, output_dim=16)
    config.input_embedding_dim = 16
    config.hidden_size = 32
    torch.manual_seed(seed)
    return build_planner(config)


def checkpoint_of(planner: torch.nn.Module) -> dict[str, torch.Tensor]:
    """What read_checkpoint would return for this planner, plus a reference-policy tensor."""
    state = {CHECKPOINT_PREFIX + k: v.clone() for k, v in planner.state_dict().items()}
    state[CHECKPOINT_PREFIX + "old_policy.feature_encoder.weight"] = torch.zeros(3, 3)
    return state


def test_config_of_the_released_model() -> None:
    config = make_config()
    assert (config.action_dim, config.action_horizon) == (3, 8)
    assert config.input_embedding_dim == 384
    assert (config.sampling_method, config.num_inference_steps, config.grpo) == ("ddim", 5, False)
    assert config.diffusion_model_cfg["num_layers"] == 16


def test_planner_input_sizes_match_our_data() -> None:
    planner = tiny_planner(0)
    state = planner.state_dict()
    assert state["his_traj_encoder.fc1.weight"].shape[1] == 12      # 4 history poses x 3
    assert state["ego_status_encoder.fc1.weight"].shape[1] == 8     # STATUS_DIM
    assert state["feature_encoder.weight"].shape[1] == 1536         # VLM hidden size
    assert state["action_decoder.fc2.weight"].shape[0] == 3         # (x, y, heading)


def test_load_copies_every_tensor() -> None:
    source, target = tiny_planner(1), tiny_planner(2)
    assert not torch.equal(source.feature_encoder.weight, target.feature_encoder.weight)
    count = load_planner_weights(target, checkpoint_of(source))
    assert count == len(source.state_dict())
    for name, tensor in source.state_dict().items():
        assert torch.equal(tensor, target.state_dict()[name]), name


def test_old_policy_tensors_are_ignored() -> None:
    planner = tiny_planner(1)
    state = checkpoint_of(planner)          # contains a (3, 3) old_policy tensor that fits nowhere
    assert load_planner_weights(planner, state) == len(planner.state_dict())


def test_missing_tensor_raises() -> None:
    planner = tiny_planner(1)
    state = checkpoint_of(planner)
    del state[CHECKPOINT_PREFIX + "feature_encoder.weight"]
    with pytest.raises(ValueError, match="missing"):
        load_planner_weights(tiny_planner(2), state)


def test_wrong_shape_raises() -> None:
    state = checkpoint_of(tiny_planner(1))
    state[CHECKPOINT_PREFIX + "feature_encoder.weight"] = torch.zeros(5, 1536)
    with pytest.raises(ValueError, match="wrong shape"):
        load_planner_weights(tiny_planner(2), state)


def test_unknown_tensor_raises() -> None:
    state = checkpoint_of(tiny_planner(1))
    state[CHECKPOINT_PREFIX + "something_new.weight"] = torch.zeros(2)
    with pytest.raises(ValueError, match="unexpected"):
        load_planner_weights(tiny_planner(2), state)


def test_tensor_without_prefix_raises() -> None:
    state = checkpoint_of(tiny_planner(1))
    state["backbone.weight"] = torch.zeros(2)
    with pytest.raises(ValueError, match="unexpected"):
        load_planner_weights(tiny_planner(2), state)


def test_failed_load_leaves_planner_unchanged() -> None:
    target = tiny_planner(2)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    state = checkpoint_of(tiny_planner(1))
    del state[CHECKPOINT_PREFIX + "feature_encoder.bias"]
    with pytest.raises(ValueError):
        load_planner_weights(target, state)
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())


def test_grpo_only_classes_are_stand_ins() -> None:
    import_upstream()
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    with pytest.raises(RuntimeError, match="GRPO"):
        PDMScorer()


def test_read_checkpoint_with_config_objects(tmp_path: Path) -> None:
    omegaconf = pytest.importorskip("omegaconf")
    path = tmp_path / "x.ckpt"
    torch.save({"state_dict": {"agent.action_head.a": torch.arange(3.0)},
                "hyper_parameters": omegaconf.OmegaConf.create({"lr": 0.1, "names": ["a", "b"]})}, path)
    state = read_checkpoint(path)
    assert list(state) == ["agent.action_head.a"]
    assert state["agent.action_head.a"].tolist() == [0.0, 1.0, 2.0]


class Unwelcome:
    """Stands for any class that has no business in a checkpoint."""


def test_read_checkpoint_refuses_unknown_classes(tmp_path: Path) -> None:
    path = tmp_path / "x.ckpt"
    torch.save({"state_dict": {}, "evil": Unwelcome()}, path)
    with pytest.raises(pickle.UnpicklingError):
        read_checkpoint(path)


def test_load_trained_weights_fills_planner_and_returns_steps(tmp_path):
    trained = torch.nn.Linear(3, 2)
    torch.save({"planner": trained.state_dict(), "optimizer": {}, "step": 100}, tmp_path / "last.pt")
    planner = torch.nn.Linear(3, 2)

    assert load_trained_weights(planner, tmp_path / "last.pt") == 100
    assert torch.equal(planner.weight, trained.weight)
    assert torch.equal(planner.bias, trained.bias)
