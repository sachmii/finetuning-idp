#!/bin/bash
#SBATCH --job-name=check-export-augustus
#SBATCH --partition=debug          # trial export of job 7452
#SBATCH --gres=shard:rtxpro6000:20 # about 20 GB for inference, not measured yet
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G                  # loading took 21.4 GiB in job 7103
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out    # logs/ must exist

set -euo pipefail
source slurm/notify.sh            # push message when the job ends

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

source ~/envs/augustus/bin/activate
export PYTHONPATH=/bulk/users/$USER/models/augustus/framework_code
python3 -u -m scripts.check_export_augustus \
    --model /bulk/users/$USER/models/augustus \
    --exported /data/$USER/runs/recogdrive-ft/export-augustus-7452/checkpoint-best \
    --video-root /bulk/users/$USER/carla_szenarien \
    --label-root /bulk/users/$USER/carla_szenarien_labels

echo "Done $(date)"
