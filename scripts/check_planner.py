"""Load the pretrained planner and run it once on random inputs (Slurm job only).

Checks that the released checkpoint matches the planner we build (exact match of
every tensor), that a training step and a sampling step run, and that the outputs
have the expected shapes. The inputs are random numbers, so the printed
trajectories are NOT meaningful driving; only shapes and finiteness are checked.

Usage (inside a Slurm job, from the project root):
    python3 -m scripts.check_planner --checkpoint /bulk/users/$USER/models/recogdrive/ReCogDrive-2B-RL/ReCogDrive_Diffusion_Planner_2B_RL.ckpt
"""
import argparse
import time
from pathlib import Path

import torch
from transformers.feature_extraction_utils import BatchFeature

from recogdrive_ft.planner import build_planner, load_planner_weights, make_config, read_checkpoint
from recogdrive_ft.vlm_input import MAX_LENGTH

BATCH, VLM_DIM = 2, 1536


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def random_inputs(device: str) -> tuple[torch.Tensor, BatchFeature]:
    """Random VLM features and a straight 10 m/s trajectory as target, in the shapes the planner expects."""
    vl_features = torch.randn(BATCH, MAX_LENGTH, VLM_DIM, device=device)
    history = torch.tensor([[-15.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    future = torch.tensor([[5.0 * k, 0.0, 0.0] for k in range(1, 9)])
    status = torch.tensor([0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
    inputs = BatchFeature(data={
        "state": torch.cat([status, history.flatten()]).repeat(BATCH, 1).to(device),
        "his_traj": history.flatten().repeat(BATCH, 1).to(device),
        "status_feature": status.repeat(BATCH, 1).to(device),
        "action": future.repeat(BATCH, 1, 1).to(device),
    })
    return vl_features, inputs


def main() -> None:
    """Load, check, run one training and one sampling step."""
    args = parse_args()

    start = time.perf_counter()
    planner = build_planner(make_config())
    state_dict = read_checkpoint(args.checkpoint)
    loaded = load_planner_weights(planner, state_dict)
    planner = planner.to(args.device)
    n_params = sum(p.numel() for p in planner.parameters())
    n_trainable = sum(p.numel() for p in planner.parameters() if p.requires_grad)
    print(f"loaded {loaded} tensors of {len(state_dict)} in the checkpoint in {time.perf_counter() - start:.1f} s")
    print(f"parameters: {n_params / 1e6:.1f} M, trainable: {n_trainable / 1e6:.1f} M")

    vl_features, inputs = random_inputs(args.device)

    planner.train()
    loss = planner(vl_features, inputs)["loss"]
    print(f"training step: loss {loss.item():.4f}, finite: {bool(torch.isfinite(loss))}")

    planner.eval()
    with torch.no_grad():
        output = planner.get_action(vl_features, BatchFeature(data={
            "state": inputs["state"], "his_traj": inputs["his_traj"], "status_feature": inputs["status_feature"],
        }))
    pred = output["pred_traj"]
    print(f"sampling step: pred_traj shape {tuple(pred.shape)}, dtype {pred.dtype}, finite: {bool(torch.isfinite(pred).all())}")
    print(f"pred_traj[0] (random inputs, not meaningful): {pred[0].tolist()}")


if __name__ == "__main__":
    main()
