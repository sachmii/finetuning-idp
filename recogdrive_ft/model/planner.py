"""
Build the ReCogDrive diffusion planner and load its pretrained weights.

The planner code is the unchanged upstream file. It imports navsim and nuplan
only for the GRPO reward, which supervised fine-tuning does not use. Both are not
installed, so stand-in modules are registered that raise an error when used.

Upstream's loader silently skips tensors that do not match. load_planner_weights
raises an error instead.
"""
import importlib
import sys
import types
from pathlib import Path
from typing import Any

import torch

UPSTREAM_DIR = Path.home() / "projects/RecogDrive-upstream/recogdrive/navsim/agents/recogdrive"
UPSTREAM_PACKAGE = "recogdrive_upstream"       # name under which the upstream folder is imported

CHECKPOINT_PREFIX = "agent.action_head."        # Lightning wraps the planner as agent.action_head
IGNORED_PREFIX = "old_policy."                  # reference-policy copy of the RL run, not needed here

# modules that upstream imports for GRPO only: name -> names it must provide
STAND_INS = {
    "navsim.common.dataclasses": ["Trajectory"],
    "navsim.common.dataloader": ["MetricCacheLoader"],
    "navsim.evaluate.pdm_score": ["pdm_score"],
    "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer": ["PDMScorer", "PDMScorerConfig"],
    "navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator": ["PDMSimulator"],
    "nuplan.planning.simulation.trajectory.trajectory_sampling": ["TrajectorySampling"],
}

# the "small" preset of make_recogdrive_config in upstream recogdrive_agent.py
SMALL_DIT = {"num_heads": 8, "head_dim": 48, "num_layers": 16, "output_dim": 512,
             "dropout": 0.0, "attention_bias": True, "norm_eps": 1e-5, "interleave_attention": True}
SMALL_EMBEDDING_DIM = 384


class _NotAvailable:
    """Placeholder for a class that only GRPO training needs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(f"{type(self).__name__} is not available: it is only needed for GRPO training")


class _PlainConfig:
    """
    Stand-in for a settings class that only stores its arguments.

    Needed because upstream creates a PDMScorerConfig even without GRPO.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


def _register_stand_ins() -> None:
    """Register the stand-in modules in sys.modules, keeping existing ones."""
    for module_name, attributes in STAND_INS.items():
        parts = module_name.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name not in sys.modules:
                module = types.ModuleType(name)
                module.__path__ = []             # makes it a package, so submodules can be imported
                sys.modules[name] = module
        leaf = sys.modules[module_name]
        for attribute in attributes:
            if not hasattr(leaf, attribute):
                base = _PlainConfig if attribute == "PDMScorerConfig" else _NotAvailable
                setattr(leaf, attribute, type(attribute, (base,), {}))


def import_upstream(upstream_dir: Path = UPSTREAM_DIR) -> types.ModuleType:
    """
    Import upstream's planner module without installing navsim.

    The folder is registered as the package recogdrive_upstream, so that its relative
    imports work.

    :param upstream_dir: folder navsim/agents/recogdrive of the upstream repository
    :return: the module recogdrive_diffusion_planner
    """
    if UPSTREAM_PACKAGE not in sys.modules:
        _register_stand_ins()
        package = types.ModuleType(UPSTREAM_PACKAGE)
        package.__path__ = [str(upstream_dir)]
        sys.modules[UPSTREAM_PACKAGE] = package
    return importlib.import_module(f"{UPSTREAM_PACKAGE}.recogdrive_diffusion_planner")


def make_config(upstream_dir: Path = UPSTREAM_DIR) -> Any:
    """
    Build the configuration of the released small planner.

    Embedding size 384, 8 future poses (x, y, heading), DDIM with 5 steps, no GRPO.

    :param upstream_dir: folder navsim/agents/recogdrive of the upstream repository
    :return: a ReCogDriveDiffusionPlannerConfig
    """
    module = import_upstream(upstream_dir)
    config = module.ReCogDriveDiffusionPlannerConfig(
        diffusion_model_cfg=dict(SMALL_DIT),
        action_dim=3,
        action_horizon=8,
        input_embedding_dim=SMALL_EMBEDDING_DIM,
        sampling_method="ddim",
        num_inference_steps=5,
        grpo=False,
        model_dtype="float16",
    )
    config.vlm_size = "small"        # feature_encoder takes the 1536 features of the 2B VLM
    return config


def build_planner(config: Any, upstream_dir: Path = UPSTREAM_DIR) -> torch.nn.Module:
    """Create a randomly initialised float32 planner on the CPU."""
    module = import_upstream(upstream_dir)
    return module.ReCogDriveDiffusionPlanner(config)


def read_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    """
    Read the state dict of a Lightning checkpoint without running pickled code.

    weights_only stays on; only the omegaconf classes and containers stored in the
    file are allowed in addition.

    :param path: path of the .ckpt file
    :return: dict from tensor name (prefix "agent.action_head.") to tensor
    """
    import collections
    import typing

    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode

    allowed = [ListConfig, DictConfig, ContainerMetadata, Metadata, AnyNode, typing.Any,
               list, dict, int, collections.defaultdict]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return checkpoint["state_dict"]


def load_planner_weights(planner: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> int:
    """
    Copy the checkpoint tensors into the planner and require an exact match.

    The reference copy under old_policy is ignored. All other tensors of checkpoint
    and planner must agree in name and shape.

    :param planner: planner to fill
    :param state_dict: as returned by read_checkpoint
    :return: number of loaded tensors
    :raises ValueError: if names or shapes do not match
    """
    planner_state = planner.state_dict()
    loaded: dict[str, torch.Tensor] = {}
    unexpected = []
    for name, tensor in state_dict.items():
        if not name.startswith(CHECKPOINT_PREFIX):
            unexpected.append(name)
            continue
        short = name[len(CHECKPOINT_PREFIX):]
        if short.startswith(IGNORED_PREFIX):
            continue
        if short not in planner_state:
            unexpected.append(name)
        else:
            loaded[short] = tensor

    missing = sorted(set(planner_state) - set(loaded))
    wrong_shape = [f"{k}: checkpoint {tuple(v.shape)}, planner {tuple(planner_state[k].shape)}"
                   for k, v in loaded.items() if v.shape != planner_state[k].shape]
    if unexpected or missing or wrong_shape:
        raise ValueError(
            f"checkpoint does not match the planner: {len(unexpected)} unexpected {unexpected[:3]}, "
            f"{len(missing)} missing {missing[:3]}, {len(wrong_shape)} wrong shape {wrong_shape[:3]}"
        )
    planner.load_state_dict(loaded, strict=True)
    return len(loaded)


def load_planner(checkpoint: Path, device: str = "cpu", upstream_dir: Path = UPSTREAM_DIR) -> torch.nn.Module:
    """
    Build the released small planner and load its weights.

    :param checkpoint: path of ReCogDrive_Diffusion_Planner_2B_RL.ckpt
    :param device: target device
    :param upstream_dir: folder navsim/agents/recogdrive of the upstream repository
    :return: float32 planner in training mode
    :raises ValueError: if the checkpoint does not match
    """
    planner = build_planner(make_config(upstream_dir), upstream_dir)
    load_planner_weights(planner, read_checkpoint(checkpoint))
    return planner.to(device)


def load_trained_weights(planner: torch.nn.Module, path: Path) -> int:
    """
    Copy the planner weights of a training checkpoint into the planner.

    :param planner: planner to fill, built like the trained one
    :param path: file written by save_checkpoint
    :return: number of training steps done when the file was written
    :raises FileNotFoundError: if there is no file at path
    :raises RuntimeError: if names or shapes do not match
    """
    checkpoint = torch.load(path, map_location="cpu")
    planner.load_state_dict(checkpoint["planner"])
    return checkpoint["step"]
