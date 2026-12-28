#!/bin/bash
#SBATCH --job-name=check-augustus
#SBATCH --partition=debug          # at most 1 hour, high priority
#SBATCH --gres=shard:rtxpro6000:40 # about 40 GB; full backward of the 2B model, not measured yet
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G                  # first guess: 6.3 GB checkpoint on the CPU plus model build
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out    # logs/ must exist

set -euo pipefail
source slurm/notify.sh            # push message when the job ends

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

source ~/envs/augustus/bin/activate
python3 -m scripts.check_augustus \
    --model /bulk/users/$USER/models/augustus \
    --video-root /bulk/users/$USER/carla_szenarien \
    --label-root /bulk/users/$USER/carla_szenarien_labels

echo "Done $(date)"
