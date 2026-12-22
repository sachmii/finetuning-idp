"""Masked training loss for the diffusion planner.

planner_training_loss follows the DDIM branch of
ReCogDriveDiffusionPlanner.forward in the upstream repository
(recogdrive_diffusion_planner.py, lines 446-511). The only difference is that
waypoints outside the planner's output range do not count in the loss.
"""

import torch
from transformers.feature_extraction_utils import BatchFeature

from recogdrive_ft.training.losses import masked_mse


def planner_training_loss(
    planner: torch.nn.Module,
    vl_features: torch.Tensor,
    action_input: BatchFeature,
    future_out_of_range: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the training loss of the diffusion planner for one batch.

    :param planner: diffusion planner configured for DDIM
    :param vl_features: VLM hidden states (B, S, 1536)
    :param action_input: "his_traj" (B, 12), "status_feature" (B, 8) and the target
                         "action" (B, 8, 3) in metres and radians
    :param future_out_of_range: bool tensor (B, 8), True means the target waypoint is
                                outside the planner's output range
    :return: scalar loss with gradient
    """
    # conditioning (copied from upstream)
    vl_embeds = planner.feature_encoder(vl_features)
    his_traj_features = planner.his_traj_encoder(
        action_input.his_traj.unsqueeze(1)
    ).repeat(1, planner.config.action_horizon, 1)
    ego_status_features = planner.ego_status_encoder(action_input.status_feature)

    # forward diffusion: mix the target with noise (copied from upstream)
    gt_actions = planner.norm_odo(action_input.action)
    noise = torch.randn_like(gt_actions)
    t = planner.sample_time(gt_actions.shape[0], device=gt_actions.device, dtype=gt_actions.dtype)
    noisy_actions = (
        planner.extract(planner.ddpm_sqrt_alphas_cumprod, t, gt_actions.shape) * gt_actions
        + planner.extract(planner.ddpm_sqrt_one_minus_alphas_cumprod, t, gt_actions.shape) * noise
    )

    # noise prediction (copied from upstream)
    action_features = planner.action_encoder(noisy_actions, t)
    if hasattr(planner, "position_embedding"):
        pos_ids = torch.arange(action_features.shape[1], device=gt_actions.device)
        action_features += planner.position_embedding(pos_ids)
    vl_embeds_mean = vl_embeds.mean(1).unsqueeze(1).repeat(1, planner.config.action_horizon, 1)
    fused_input = planner.fusion_projector(
        torch.cat((his_traj_features, vl_embeds_mean, action_features), dim=2)
    )
    model_output = planner.model(fused_input, vl_embeds, ego_status_features, t)
    pred_noise = planner.action_decoder(model_output)

    # loss: upstream uses F.mse_loss(pred_noise, noise) here
    valid = ~future_out_of_range  # True = waypoint counts
    loss = masked_mse(pred_noise, noise, valid)

    return loss
