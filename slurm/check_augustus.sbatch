#!/bin/bash
#SBATCH --job-name=check-augustus
#SBATCH --partition=debug          # at most 1 hour, high priority
#SBATCH --gres=shard:rtxpro6000:64 # about 64 GB; measured peak 58.6 GiB (job 7103, batch size 2)
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G                  # measured 21.4 GiB (job 7103) plus buffer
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
