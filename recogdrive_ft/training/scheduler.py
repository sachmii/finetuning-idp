"""Learning rate schedule of upstream ReCogDrive, counted in training steps."""

import importlib

import torch

from recogdrive_ft.model.planner import UPSTREAM_PACKAGE, import_upstream

WARMUP_FRACTION = 3 / 200       # upstream: 3 warmup epochs of 200
MIN_LR = 1e-6


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, lr: float) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Build upstream's WarmupCosLR for a run of total_steps training steps.

    Upstream steps it once per epoch. We step it once per batch, so its arguments
    "epochs" and "warmup_epochs" are numbers of steps here.

    :param optimizer: optimizer whose learning rate is scheduled
    :param total_steps: number of training steps of the whole run
    :param lr: highest learning rate
    :return: scheduler; call step() after every optimizer step
    """
    import_upstream()
    module = importlib.import_module(f"{UPSTREAM_PACKAGE}.utils.lr_scheduler")
    warmup_steps = max(1, round(total_steps * WARMUP_FRACTION))
    return module.WarmupCosLR(optimizer=optimizer, lr=lr, min_lr=MIN_LR, warmup_epochs=warmup_steps,
                              epochs=max(total_steps, warmup_steps + 1))
