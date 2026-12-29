"""Save and restore the trained part of an AUGUstus fine-tuning run."""
import os
from pathlib import Path

import torch


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int) -> None:
    """
    Save the trainable weights, the optimizer and the step number.

    Frozen weights are left out, they come from the original checkpoint. An existing
    file at path stays intact if writing fails.

    :param path: target file, e.g. <output_dir>/last.pt
    :param model: model whose trainable parameters are saved
    :param optimizer: optimizer to save
    :param step: number of training steps done so far
    """
    weights = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
    result = {"model": weights, "optimizer": optimizer.state_dict(), "step": step}
    helper = path.with_suffix(".tmp")

    torch.save(result, helper)
    os.replace(helper, path)


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """
    Restore trainable weights and optimizer in place from a file of save_checkpoint.

    :return: number of training steps done when the file was written
    :raises ValueError: if the saved weights are not exactly the trainable ones of the model
    """
    checkpoint = torch.load(path, 'cpu')
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(checkpoint["model"]) != trainable:
        raise ValueError(f"saved weights in {path} do not match the trainable parameters")

    model.load_state_dict(checkpoint["model"], strict=False)
    optimizer.load_state_dict(checkpoint["optimizer"])

    return checkpoint["step"]
