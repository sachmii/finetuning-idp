"""Supervised fine-tuning of the diffusion planner with a frozen VLM."""
import os
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from recogdrive_ft.evaluation.evaluate import build_planner_inputs
from recogdrive_ft.training.planner_loss import planner_training_loss


MAX_GRAD_NORM = 1.0             # upstream trainer: gradient_clip_val


def train_step(
    vlm: Any,
    planner: torch.nn.Module,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """
    Update the planner weights once, using one batch.

    Encode the images with the frozen VLM, compute the masked planner loss against
    the true future, and take one optimizer step. Only gradients of this batch may
    be used. Before the step, limit the norm of all gradients together to
    MAX_GRAD_NORM.

    You can assume that the planner is in training mode and that the optimizer
    holds its parameters.

    :param vlm: frozen backbone with encode(pixel_values, questions)
    :param planner: diffusion planner to train
    :param batch: one batch as built by collate
    :param optimizer: optimizer of the planner parameters
    :param device: device of the planner
    :return: the loss of this batch as a float, computed before the update
    """
    dtype = next(planner.parameters()).dtype

    hidden_states, _ = vlm.encode(list(batch["pixel_values"]), batch["question"])
    planner_inputs = build_planner_inputs(batch, dtype, device)
    planner_inputs["action"] = batch["future"].to(device=device, dtype=dtype)

    hidden_states = hidden_states.to(device=device, dtype=dtype)
    out_of_range = batch["future_out_of_range"].to(device)

    optimizer.zero_grad()
    loss = planner_training_loss(planner, hidden_states, planner_inputs, out_of_range)

    loss.backward()
    clip_grad_norm_(planner.parameters(), MAX_GRAD_NORM)
    optimizer.step()

    return loss.item()


def save_checkpoint(path: Path, planner: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int) -> None:
    """
    Save everything that is needed to continue the training later.

    The file holds a dict with the keys "planner" and "optimizer" (their state
    dicts) and "step". A job can be killed while writing, so an existing file at
    path must never be left half written.

    You can assume that the folder of path exists.

    :param path: target file, e.g. <output_dir>/last.pt
    :param planner: planner to save
    :param optimizer: optimizer to save
    :param step: number of training steps done so far
    """
    result = {"planner": planner.state_dict(), "optimizer": optimizer.state_dict(), "step": step}
    helper = path.with_suffix(".tmp")

    torch.save(result, helper)
    os.replace(helper, path)


def train(
    vlm: Any,
    planner: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: str,
    output_dir: Path,
    epochs: int,
    save_every: int,
) -> int:
    """
    Train the planner for several epochs and save checkpoints on the way.

    One epoch is one pass over the loader. Steps are counted across epochs,
    starting with 1. After every save_every-th step and after the last step the
    state is saved to <output_dir>/last.pt. At the end of every epoch print the
    epoch number, the step count and the mean loss of this epoch.

    You can assume that the loader yields at least one batch.

    :param vlm: frozen backbone
    :param planner: diffusion planner to train
    :param loader: DataLoader that uses collate
    :param optimizer: optimizer of the planner parameters
    :param scheduler: learning rate schedule, advanced once after every training step
    :param device: device of the planner
    :param output_dir: folder for the checkpoint, created if missing
    :param epochs: number of passes over the loader
    :param save_every: steps between two checkpoints
    :return: total number of training steps
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "last.pt"

    step_counter = 0
    planner.train()

    for epoch in range(1, epochs + 1):
        losses = []

        for batch in loader:
            loss = train_step(vlm, planner, batch, optimizer, device)
            scheduler.step()
            step_counter += 1
            losses.append(loss)

            if step_counter % save_every == 0:
                save_checkpoint(checkpoint_path, planner, optimizer, step_counter)

        print(f"Epoch: {epoch}, step count: {step_counter}, mean loss: {sum(losses) / len(losses):.4f}")

    save_checkpoint(checkpoint_path, planner, optimizer, step_counter)
    return step_counter
    