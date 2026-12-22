# finetuning-idp

Fine-tuning [ReCogDrive](https://github.com/xiaomi-research/recogdrive) (InternVL-2B VLM + diffusion planner) on CARLA 0.9.16 renders (EDGAR rig, 4 cameras, 960x600, 10 Hz).

**Status: work in progress.** Nothing has been trained yet; the data pipeline and model plumbing are being built and verified.

## Plan

| Stage | What is trained | State |
|-------|-----------------|-------|
| A | Diffusion planner only, VLM frozen (run online, not cached) | in progress |
| B | + LoRA on the VLM | planned |
| C | Full fine-tuning | planned |

Closed-loop evaluation is planned later in the IDP framework (Town10 / Town03), not on the training cluster.

### Done so far
- Dataset reading, train/val split by route group, target-range statistics
- Frame decoding and VLM input (tiles, prompt), checked against the upstream implementation
- Planner construction and strict loading of the released RL checkpoint (code written, check job not yet run)
- VLM time/memory measurement: about 0.14 s per sample, batching gives no speed-up

### Open
- Collate function and training loop for stage A
- Loss masking for out-of-range waypoints (needs a custom planner forward)
- Comparing our VLM features against upstream reference output
- Risk: the checkpoint is RL-trained, pure imitation may degrade it

## Layout

```
recogdrive_ft/    library code
  data/           CARLA data, features, frame decoding, datasets, collate
  model/          frozen VLM, VLM input, diffusion planner
  training/       loss functions, training step
  evaluation/     metrics, open-loop evaluation
scripts/          command-line tools, run from the project root
slurm/            sbatch files, submit from the project root
tests/            pytest tests, same subfolders as recogdrive_ft/
logs/             Slurm output (not tracked)
```

Test and CLI code stay separate from library code.

## Usage

Everything heavy runs through Slurm; only light checks run directly.

```bash
python3 -m pytest                          # unit tests
python3 -m scripts.<name> --help           # a command-line tool
sbatch slurm/<file>.sbatch                 # a cluster job, output goes to logs/
```

## Data and storage

Code lives in `~/projects/`. Videos, labels, model weights and run results are kept outside the repo (`/bulk/users/$USER/`, `/data/$USER/runs/`) and are not tracked.

Data facts that matter:
- `ego.csv` pose is the rear axle, map frame (x east, y north), yaw CCW from +x, unsmoothed; the vehicle centre is 1.5203 m ahead.
- No traffic lights, no navigation commands, no recovery data.
- Train/val split key is `group_id` without the `_v1` suffix, because `Fahrt_NN` and `Fahrt_NN_v1` are the same route.
- The planner normalises targets itself, so the dataset must not normalise them.

## Environment

Python 3.10, PyTorch, transformers 4.45.2, diffusers 0.35.2. Pinned: `huggingface-hub<1.0`, `diffusers<0.36`. Checkpoints are loaded with `weights_only=True` and an allowlist, never with plain `weights_only=False`.
