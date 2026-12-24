#!/bin/bash
#SBATCH --job-name=check-planner
#SBATCH --partition=debug          # at most 1 hour, high priority
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G                   # first guess: planner 0.3 GB + checkpoint 0.6 GB + one batch of random features 0.04 GB
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out    # logs/ must exist

set -euo pipefail
source slurm/notify.sh            # push message when the job ends

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"

source ~/envs/recogdrive-ft/bin/activate
python3 -m scripts.check_planner \
    --checkpoint /bulk/users/$USER/models/recogdrive/ReCogDrive-2B-RL/ReCogDrive_Diffusion_Planner_2B_RL.ckpt

echo "Done $(date)"
