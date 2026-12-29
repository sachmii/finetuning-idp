#!/bin/bash
#SBATCH --job-name=train-augustus-full
#SBATCH --partition=main
#SBATCH --gres=shard:rtxpro6000:44 # job 7428 measured 37.0 GiB; leaves 52 shards for another job
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G                  # job 7428: 23.5 GiB including 4 data workers
#SBATCH --time=3-00:00:00          # one epoch: 25 to 40 h (jobs 7344 and 7428)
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
    --lm-weight 0 --val-every 5000

echo "Done $(date)"
