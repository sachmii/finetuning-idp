#!/bin/bash
#SBATCH --job-name=check-env
#SBATCH --partition=debug          # 1 Stunde Maximum, hohe Prioritaet
#SBATCH --gres=shard:8             # etwa 8 GB der GPU, geteilt mit anderen Shard-Auftraegen
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G                   # gilt fuer den ganzen Auftrag
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out    # logs/ muss existieren

set -euo pipefail
source slurm/notify.sh            # push message when the job ends

echo "Job $SLURM_JOB_ID auf $(hostname), gestartet $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

source ~/envs/recogdrive-ft/bin/activate
python3 scripts/check_env.py

echo "Fertig $(date)"c