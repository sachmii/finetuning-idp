"""Validation loss of AUGUstus, used to choose the best checkpoint."""
import torch
from torch.utils.data import DataLoader


def validation_loss(model: torch.nn.Module, loader: DataLoader, device: str, seed: int) -> float:
    """
    Mean loss per sample over the loader.

    Noise and time steps depend only on seed, so the same weights give the same value.
    Weights, gradients, model mode and random state are left as they were.

    :param model: AUGUstus model, its output has a "loss" averaged over the batch
    :param loader: validation batches as built by upstream's TransfusionCollator, without shuffling
    :param device: device of the model
    :param seed: seed of noise and time steps
    """
    total_loss = 0.0
    count = 0

    with torch.random.fork_rng():
        torch.manual_seed(seed)
        was_training = model.training
        model.eval()

        for batch in loader:
            batch = {name: value.to(device) for name, value in batch.items()}

            with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
                output = model(**batch)
                batch_size = batch["actions"].shape[0]

                total_loss += output.loss.item() * batch_size
                count += batch_size

    model.train(was_training)
    return total_loss / count
