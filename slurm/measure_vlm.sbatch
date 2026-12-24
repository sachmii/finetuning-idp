#!/bin/bash
#SBATCH --job-name=measure-vlm
#SBATCH --partition=debug          # at most 1 hour, high priority
#SBATCH --gres=gpu:1               # one full GPU: the measurement needs the real memory numbers
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G                  # first guess (model 4 GB + tiles of 32 samples ~1 GB); adjust after the first run
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out    # logs/ must exist

set -euo pipefail
source slurm/notify.sh            # push message when the job ends

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

source ~/envs/recogdrive-ft/bin/activate
python3 -m scripts.measure_vlm \
    --video-root /bulk/users/$USER/carla_szenarien \
    --label-root /bulk/users/$USER/carla_szenarien_labels \
    --checkpoint /bulk/users/$USER/models/recogdrive/ReCogDrive-VLM-2B

echo "Done $(date)"
