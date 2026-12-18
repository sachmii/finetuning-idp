"""Build the ReCogDrive diffusion planner and load the pretrained weights.

The planner code is the unchanged upstream file (read-only). It imports navsim
and nuplan at the top, but only for the GRPO reward scoring, which supervised
fine-tuning never calls. Neither package is installed here, so stand-in modules
are registered for exactly those names before the import; using one of them
raises an error instead of doing something wrong silently.

Upstream's own loader (ReCogDriveAgent.initialize) skips every checkpoint
tensor whose name or shape does not match, without a message. load_planner_weights
is strict instead: a planner that does not match the checkpoint is an error.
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
    """Placeholder for a class that only the GRPO training path needs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(f"{type(self).__name__} is not available: it is only needed for GRPO training")


class _PlainConfig:
    """Stand-in for a settings class: it only stores its keyword arguments.

    Upstream creates a PDMScorerConfig as a default value whenever a planner
    config is built, even without GRPO, so this one must be constructible.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


def _register_stand_ins() -> None:
    """Put the stand-in modules into sys.modules (names that already exist are left alone)."""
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
    Import upstream's recogdrive_diffusion_planner module without installing navsim.

    The upstream folder is registered as the package `recogdrive_upstream`, so its
    relative imports (.blocks.encoder, .recogdrive_dit) work.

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
    Planner configuration of the released "small" model, as ReCogDriveAgent builds it:
    embedding 384, 8 future poses of (x, y, heading), DDIM sampling with 5 steps, no GRPO.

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
    """Create a planner with randomly initialised weights on the CPU (float32)."""
    module = import_upstream(upstream_dir)
    return module.ReCogDriveDiffusionPlanner(config)


def read_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    """
    Read the state dict of a Lightning checkpoint without running pickled code.

    The file also holds omegaconf config objects, so those classes (and a few
    plain containers the old pickle names) are allowed explicitly; weights_only
    stays on, so anything else in the file makes the load fail.

    :param path: path to the .ckpt file
    :return: mapping from name (with the "agent.action_head." prefix) to tensor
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
    Copy checkpoint tensors into the planner, requiring an exact match.

    Tensors named agent.action_head.<name> go to the planner's <name>. Tensors
    under agent.action_head.old_policy. are ignored (reference copy of the RL run).
    Every other checkpoint tensor and every planner tensor must match in name and
    shape, otherwise this raises.

    :param planner: the planner to fill
    :param state_dict: as returned by read_checkpoint
    :return: number of tensors loaded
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
    Build the released small planner and load its pretrained weights.

    :param checkpoint: path to ReCogDrive_Diffusion_Planner_2B_RL.ckpt
    :param device: where to put the planner
    :return: the planner (float32, training mode as nn.Module creates it)
    :raises ValueError: if the checkpoint does not match
    """
    planner = build_planner(make_config(upstream_dir), upstream_dir)
    load_planner_weights(planner, read_checkpoint(checkpoint))
    return planner.to(device)
