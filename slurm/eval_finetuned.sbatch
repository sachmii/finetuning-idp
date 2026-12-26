#!/bin/bash
#SBATCH --job-name=eval-finetuned
#SBATCH --partition=debug
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out    #     %x = job name, %j = job id. logs/ must exist!

set -euo pipefail                  # fail loudly rather than limping on
source slurm/notify.sh            # push message when the job ends

# --- provenance: makes an old log file interpretable ------------------------
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'not a git repo')"
echo "----------------------------------------------------------------"

# --- environment ------------------------------------------------------------
source ~/envs/recogdrive-ft/bin/activate
# FLASH=1: VLM with FlashAttention, installed outside the venv so that other runs stay unchanged
if [ "${FLASH:-0}" = 1 ]; then export PYTHONPATH=$HOME/envs/flash-attn-addon; fi

# --- don't oversubscribe the CPU --------------------------------------------
# Without this, every BLAS call tries to use all 32 threads regardless of what
# Slurm allocated, and concurrent jobs grind against each other.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# --- the actual work --------------------------------------------------------
python3 -m scripts.eval_baseline \
    --video-root /bulk/users/$USER/carla_szenarien \
    --label-root /bulk/users/$USER/carla_szenarien_labels \
    --vlm-checkpoint /bulk/users/$USER/models/recogdrive/ReCogDrive-VLM-2B \
    --planner-checkpoint /bulk/users/$USER/models/recogdrive/ReCogDrive-2B-RL/ReCogDrive_Diffusion_Planner_2B_RL.ckpt \
    --output-dir /data/$USER/runs/recogdrive-ft/finetuned-$SLURM_JOB_ID \
    --trained-checkpoint "${1:-/data/$USER/runs/recogdrive-ft/train-full-4996/best.pt}"   # optional: another best.pt

echo "----------------------------------------------------------------"
echo "Finished $(date)"
echo "Check what this actually used:  seff $SLURM_JOB_ID"
