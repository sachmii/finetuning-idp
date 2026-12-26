#!/bin/bash
#SBATCH --job-name=train-town05
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --gres=shard:rtxpro6000:60
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out    #     %x = job name, %j = job id. logs/ must exist!

set -euo pipefail                  # fail loudly rather than limping on
source slurm/notify.sh            # push message when the job ends

# --- provenance: makes an old log file interpretable ------------------------
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'not a git repo')"
echo "Extra arguments: $*"
git status --short               # uncommitted changes are part of this run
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
python3 -m scripts.train_planner \
    --video-root /bulk/users/$USER/carla_szenarien \
    --label-root /bulk/users/$USER/carla_szenarien_labels \
    --vlm-checkpoint /bulk/users/$USER/models/recogdrive/ReCogDrive-VLM-2B \
    --planner-checkpoint /bulk/users/$USER/models/recogdrive/ReCogDrive-2B-RL/ReCogDrive_Diffusion_Planner_2B_RL.ckpt \
    --limit 30000 \
    --epochs 3 \
    --batch-size 16 \
    --extra-video-root /bulk/users/$USER/carla_town_curves/mass_v3 \
    --extra-label-root /bulk/users/$USER/carla_town_curves/mass_v3 \
    --extra-origin carla_town05 \
    --output-dir /data/$USER/runs/recogdrive-ft/train-town05-$SLURM_JOB_ID \
    "$@"                             # e.g. --resume <run>/last.pt
    
echo "----------------------------------------------------------------"
echo "Finished $(date)"
echo "Check what this actually used:  seff $SLURM_JOB_ID"
