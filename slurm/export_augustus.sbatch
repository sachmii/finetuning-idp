#!/bin/bash
#SBATCH --job-name=export-augustus
#SBATCH --partition=debug          # trial export of the measurement run 7428
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G                  # not measured yet: the weights take about 6 GB
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out    # logs/ must exist

set -euo pipefail
source slurm/notify.sh            # push message when the job ends

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

source ~/envs/augustus/bin/activate
python3 -u -m scripts.export_augustus \
    --model /bulk/users/$USER/models/augustus \
    --trained-checkpoint /data/$USER/runs/recogdrive-ft/train-augustus-7428/best.pt \
    --output /data/$USER/runs/recogdrive-ft/export-augustus-$SLURM_JOB_ID/checkpoint-best

echo "Done $(date)"
