"""Supervised fine-tuning of AUGUstus."""
import torch
from torch.nn.utils import clip_grad_norm_

MAX_GRAD_NORM = 1.0             # upstream config: max_grad_norm


def train_step(
    model: torch.nn.Module, batch: dict[str, torch.Tensor], optimizer: torch.optim.Optimizer, device: str,
) -> float:
    """
    Update the trainable weights once, using one batch.

    :param model: AUGUstus model in training mode, its output has a "loss"
    :param batch: one batch as built by upstream's TransfusionCollator
    :param optimizer: optimizer of the trainable parameters
    :param device: device of the model
    :return: the loss of this batch as a float, computed before the update
    """
    batch = {name: value.to(device) for name, value in batch.items()}
    optimizer.zero_grad()

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        output = model(**batch)

    loss = output.loss
    loss.backward()

    clip_grad_norm_([z for z in model.parameters() if z.requires_grad], MAX_GRAD_NORM)
    optimizer.step()

    return loss.item()
