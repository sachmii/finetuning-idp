"""Supervised fine-tuning of AUGUstus."""
from itertools import islice
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from recogdrive_ft.augustus.checkpoint import save_checkpoint
from recogdrive_ft.augustus.validation import validation_loss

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


def train(
    model: torch.nn.Module,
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
    val_every: int | None = None,
) -> int:
    """
    Train for several epochs and save checkpoints on the way.

    "last.pt" holds the newest state, "best.pt" the one with the lowest validation
    loss of this run. A resumed run (start_step > 0) only does the steps that are
    left of epochs * len(loader); model, optimizer and scheduler must already be in
    the state of start_step.

    :param model: AUGUstus model
    :param loader: training batches, uses upstream's TransfusionCollator
    :param val_loader: validation batches, same collator, without shuffling
    :param optimizer: optimizer of the trainable parameters
    :param scheduler: learning rate schedule, advanced once after every training step
    :param device: device of the model
    :param output_dir: folder for the checkpoints, created if missing
    :param epochs: number of passes over the loader
    :param save_every: steps between two saves of "last.pt"
    :param val_seed: seed of the validation loss, the same for every validation
    :param start_step: training steps already done by an earlier run
    :param val_every: steps between two validations within an epoch; None validates at the end of an epoch only
    :return: total number of training steps, including start_step
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "last.pt"

    step_counter = start_step
    finished_epochs, done_in_epoch = divmod(start_step, len(loader))
    model.train()
    best_path = output_dir / "best.pt"

    best_loss = validation_loss(model, val_loader, device, val_seed)
    save_checkpoint(best_path, model, optimizer, step_counter)
    print(f"Epoch: {finished_epochs}, step count: {step_counter}, validation loss: {best_loss:.4f}")

    train_losses = []
    for epoch in range(finished_epochs + 1, epochs + 1):
        batches = loader
        if done_in_epoch:
            batches = islice(loader, len(loader) - done_in_epoch)
            done_in_epoch = 0

        for batch in batches:
            loss = train_step(model, batch, optimizer, device)
            scheduler.step()
            step_counter += 1
            train_losses.append(loss)

            if step_counter % save_every == 0:
                save_checkpoint(checkpoint_path, model, optimizer, step_counter)

            end_of_epoch = step_counter % len(loader) == 0
            if end_of_epoch or (val_every and step_counter % val_every == 0):
                val_loss = validation_loss(model, val_loader, device, val_seed)

                if val_loss < best_loss:
                    save_checkpoint(best_path, model, optimizer, step_counter)
                    best_loss = val_loss

                mean_loss = sum(train_losses) / len(train_losses)
                train_losses = []
                print(f"Epoch: {epoch}, step count: {step_counter}, mean train loss: {mean_loss:.4f}, "
                      f"validation loss: {val_loss:.4f}", flush=True)

    save_checkpoint(checkpoint_path, model, optimizer, step_counter)
    return step_counter
