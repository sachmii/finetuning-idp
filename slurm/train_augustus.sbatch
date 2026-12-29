#!/bin/bash
#SBATCH --job-name=train-augustus
#SBATCH --partition=debug          # measurement run; a full run needs main and no --limit
#SBATCH --gres=shard:rtxpro6000:48 # about 48 GB; job 7103 measured 36.7 GiB with frozen backbones, batch size 2
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G                  # first guess: 21.4 GiB main process (job 7103) plus 4 data workers
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out    # logs/ must exist

set -euo pipefail
source slurm/notify.sh            # push message when the job ends

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

source ~/envs/augustus/bin/activate
python3 -u -m scripts.train_augustus \
    --model /bulk/users/$USER/models/augustus \
    --video-root /bulk/users/$USER/carla_szenarien \
    --label-root /bulk/users/$USER/carla_szenarien_labels \
    --output-dir /data/$USER/runs/recogdrive-ft/train-augustus-$SLURM_JOB_ID \
    --limit 200 --val-step 200 --lm-weight 0

echo "Done $(date)"
