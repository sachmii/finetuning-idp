"""Open-loop evaluation: run VLM + planner on validation batches and collect error metrics."""
import torch
from torch.utils.data import DataLoader
from transformers.feature_extraction_utils import BatchFeature

from recogdrive_ft.metrics import ade, fde, heading_error


def build_planner_inputs(batch: dict, dtype: torch.dtype, device: str) -> BatchFeature:
    """
    Build the conditioning inputs of the planner from a collated batch.

    The planner needs three entries (no "action", because we sample here):
      "his_traj":       the history poses flattened to 12 numbers per sample
      "status_feature": the 8 status numbers per sample
      "state":          status first, then the flattened history (20 numbers)
    All tensors must be moved to the given device and cast to the given dtype
    (the planner weights are float32, so float32 is what we pass in practice).

    :param batch: output of collate; uses "history" (B, 4, 3) and "status" (B, 8)
    :param dtype: dtype of the planner parameters
    :param device: device the planner lives on
    :return: BatchFeature with "state" (B, 20), "his_traj" (B, 12), "status_feature" (B, 8)
    """
    his_traj = batch["history"].flatten(start_dim=1).to(device=device, dtype=dtype)
    status_feature = batch["status"].to(device=device, dtype=dtype)
    state = torch.cat([status_feature, his_traj], dim=1)
    return BatchFeature(data={
        "state": state,
        "his_traj": his_traj,
        "status_feature": status_feature,
    })


@torch.no_grad()
def evaluate(vlm, planner, loader: DataLoader, device: str) -> dict[str, torch.Tensor]:
    """
    Predict the future trajectory for every sample of the loader and measure the error.

    For each batch: encode the images and questions with the frozen VLM
    (vlm.encode(list of pixel_values per sample, questions) returns the hidden
    states and a mask), cast the hidden states to the planner dtype, call
    planner.get_action(vl_features, inputs)["pred_traj"] (shape (B, 8, 3)) and
    compare it with batch["future"]. The planner must be in eval mode.

    You can assume the loader yields dicts as produced by collate.

    :param vlm: object with encode(pixel_values: list[Tensor], questions: list[str])
    :param planner: the diffusion planner (has get_action)
    :param loader: DataLoader with collate as collate_fn
    :param device: device the planner lives on
    :return: dict with one 1-D tensor per key, one entry per sample in loader order, on the CPU:
             "ade" (m), "fde" (m), "heading" (rad), "in_range" (bool, True if no waypoint of
             the true future lies outside the planner's output range)
    """
    ades, fdes, heading_errors, in_range = [], [], [], []

    dtype = next(planner.parameters()).dtype

    for batch in loader: 
        inputs = build_planner_inputs(batch , dtype, device)
        hidden_states, _ = vlm.encode(list(batch["pixel_values"]), batch["question"])
        hidden_states = hidden_states.to(dtype)

        pred_traj = planner.get_action(hidden_states, inputs)["pred_traj"]
        future = batch["future"].to(device=device, dtype=dtype)

        ades.append(ade(pred_traj, future).cpu())
        fdes.append(fde(pred_traj, future).cpu())
        heading_errors.append(heading_error(pred_traj, future).cpu())
        in_range.append(~batch["future_out_of_range"].any(dim=1))

    return {
        "ade": torch.cat(ades),
        "fde": torch.cat(fdes),
        "heading": torch.cat(heading_errors),
        "in_range": torch.cat(in_range),
    }



def summarize(values: torch.Tensor) -> dict[str, float]:
    """
    Summarize one metric over many samples.

    :param values: 1-D tensor with one metric value per sample
    :return: dict with "mean", "median" and "p95" (95th percentile) as Python floats
    """
    return {
        "mean": values.mean().item(),
        "median": values.median().item(),
        "p95": torch.quantile(values, 0.95).item()
    }
