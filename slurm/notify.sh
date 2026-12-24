# Push a message through ntfy.sh when a job ends, successful or not.
# Source this file in every sbatch script right after "set -euo pipefail".
#
# The topic is read from ~/.config/ntfy_topic, so it is not part of the repository.
# Anyone who knows the topic can read the messages: send no names, paths or data.

notify_on_exit() {
    local status=$?
    local topic_file="$HOME/.config/ntfy_topic"
    local result="finished"
    [[ $status -eq 0 ]] || result="FAILED (exit $status)"
    [[ -r $topic_file ]] || { echo "no notification: $topic_file is missing"; return 0; }
    curl -fsS --max-time 10 -d "Job ${SLURM_JOB_ID:-?} (${SLURM_JOB_NAME:-?}) $result" \
        "https://ntfy.sh/$(<"$topic_file")" > /dev/null || echo "notification could not be sent"
}

trap notify_on_exit EXIT
trap 'exit 143' TERM          # time limit or scancel: without this, the job would count as finished
