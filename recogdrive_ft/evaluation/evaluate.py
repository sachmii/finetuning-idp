"""Open-loop evaluation of VLM and planner on validation batches."""
import torch
from torch.utils.data import DataLoader
from transformers.feature_extraction_utils import BatchFeature

from recogdrive_ft.evaluation.metrics import ade, fde, heading_error


def build_planner_inputs(batch: dict, dtype: torch.dtype, device: str) -> BatchFeature:
    """
    Conditioning of the planner for sampling.

    "state" (B, 20) is the status followed by the flattened history. "his_traj" (B, 12)
    and "status_feature" (B, 8) are passed on as well.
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
    Predict every sample of the loader and measure the errors.

    The planner has to be in eval mode.

    :return: 1-D CPU tensors with one entry per sample, in loader order: "ade" (m),
             "fde" (m), "heading" (rad) and "in_range" (True if the whole true future
             lies inside the planner's output range)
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
    Mean, median and 95th percentile of one metric.

    With an even number of samples the median is the lower of the two middle values.
    """
    return {
        "mean": values.mean().item(),
        "median": values.median().item(),
        "p95": torch.quantile(values, 0.95).item()
    }
