"""Supervised fine-tuning of the diffusion planner with a frozen VLM."""
import os
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from recogdrive_ft.evaluation.evaluate import build_planner_inputs
from recogdrive_ft.training.planner_loss import planner_training_loss
from recogdrive_ft.training.validation import validation_loss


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
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: str,
    output_dir: Path,
    epochs: int,
    save_every: int,
    val_seed: int,
    start_step: int = 0,
) -> int:
    """
    Train the planner for several epochs and save checkpoints on the way.

    A resumed run (start_step > 0) only does the steps that are left of epochs * len(loader).
    Planner, optimizer and scheduler must already be in the state of start_step.

    :param vlm: frozen backbone
    :param planner: diffusion planner to train
    :param loader: DataLoader of the training samples, uses collate
    :param val_loader: DataLoader of the validation samples, uses collate, without shuffling
    :param optimizer: optimizer of the planner parameters
    :param scheduler: learning rate schedule, advanced once after every training step
    :param device: device of the planner
    :param output_dir: folder for the checkpoints, created if missing
    :param epochs: number of passes over the loader
    :param save_every: steps between two saves of "last.pt"
    :param val_seed: seed of the validation loss, the same for every epoch
    :param start_step: training steps already done by an earlier run
    :return: total number of training steps, including start_step
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "last.pt"

    step_counter = start_step
    finished_epochs, done_in_epoch = divmod(start_step, len(loader))
    planner.train()
    best_path = output_dir / "best.pt"

    best_loss = validation_loss(vlm, planner, val_loader, device, val_seed)
    save_checkpoint(best_path, planner, optimizer, step_counter)
    print(f"Epoch: {finished_epochs}, step count: {step_counter}, validation loss: {best_loss:.4f}")

    for epoch in range(finished_epochs + 1, epochs + 1):
        train_losses = []
        batches = loader
        if done_in_epoch:           # only the rest of the interrupted epoch
            batches = islice(loader, len(loader) - done_in_epoch)
            done_in_epoch = 0

        for batch in batches:
            loss = train_step(vlm, planner, batch, optimizer, device)
            scheduler.step()
            step_counter += 1
            train_losses.append(loss)

            if step_counter % save_every == 0:
                save_checkpoint(checkpoint_path, planner, optimizer, step_counter)

        val_loss = validation_loss(vlm, planner, val_loader, device, val_seed)

        if val_loss < best_loss:
            save_checkpoint(best_path, planner, optimizer, step_counter)
            best_loss = val_loss

        mean_loss = sum(train_losses) / len(train_losses)
        print(f"Epoch: {epoch}, step count: {step_counter}, mean train loss: {mean_loss:.4f}, "
              f"validation loss: {val_loss:.4f}")

    save_checkpoint(checkpoint_path, planner, optimizer, step_counter)
    return step_counter
    