# finetuning-idp

Fine-tuning driving VLAs on CARLA 0.9.16 renders (EDGAR rig). Two models so far:

- [ReCogDrive](https://github.com/xiaomi-research/recogdrive) (InternVL-2B VLM + diffusion planner): the planner has been fine-tuned and evaluated open-loop.
- [AUGUstus](https://github.com/haha-yuki-haha/AUGUstus) (Qwen-based, three front cameras): the input pipeline and the training script are ready, only short measurement runs have been made so far.

Closed-loop evaluation happens in the separate IDP evaluation framework, not on the training machine.

## ReCogDrive

Only the diffusion planner is trained, the VLM stays frozen and runs online (stage A). Stage B (LoRA on the VLM) and C (full fine-tuning) are not started.

| Run | Training data | Steps |
|-----|---------------|-------|
| `train-full-4996` | 30,000 Munich samples, 3 epochs | 5,625 |
| `train-town05-5634` | the same plus 5,800 samples of Town05 curves, 3 epochs | 6,714 |

Open-loop errors on 1,237 validation samples (every 50th), mean ADE / FDE in metres:

| Planner | all samples | targets inside the planner's output range |
|---------|-------------|-------------------------------------------|
| released RL checkpoint | 3.84 / 8.29 | 1.93 / 4.62 |
| `train-full-4996` | 2.19 / 6.24 | 1.18 / 2.98 |
| `train-town05-5634` | 2.15 / 6.23 | 1.19 / 3.00 |

**These numbers overstate the gain over the released checkpoint.** They were measured with `eager` attention in the VLM, while upstream runs it with FlashAttention 2. The two give clearly different VLM features, and on a small set of 39 anchors the released planner does much better with FlashAttention. Training and evaluation therefore have to use the same attention implementation as the deployment. A retraining with FlashAttention (`FLASH=1`) is queued and has not run yet.

First closed-loop runs in the framework have not shown a clear overall gain.

## AUGUstus

The model code and checkpoints are used unchanged. This repository builds their inputs from our clips:

| Module (`recogdrive_ft/augustus/`) | Does |
|------------------------------------|------|
| `multiview.py` | front left, front and front right at four times, 0.5 s apart |
| `reproject.py` | renders the recorded cameras as the AUGUstus cameras |
| `cameras.py` | AUGUstus camera definitions, crop and stitching to 2048x512 |
| `prompting.py` | driving command, ego state and pose history as text |
| `processing.py` | runs the model's processor on images and prompt |
| `targets.py` | the eight future poses as training target |
| `samples.py` | dataset of training samples |
| `model.py` | loads the SFT checkpoint with upstream's code |
| `train.py`, `validation.py`, `checkpoint.py` | training loop, validation loss, saving of the trained weights |

`scripts/check_augustus.py` runs one forward and backward pass on the GPU, `scripts/train_augustus.py` trains everything except the vision and the language model. So far the training has only run for 100 steps to measure time and memory, the full epoch is still open. [docs/augustus_training_setup.md](docs/augustus_training_setup.md) (German) describes how to run it on another machine without Slurm.

Known limits of this pipeline:

- Our cameras differ from the NAVSIM-like ones AUGUstus runs with. The front view can be reproduced completely, about 30 % of each side view stays black (top). Camera positions are ignored in the conversion.
- The driving command comes from the driven path, because the clips have no route centerline.
- Samples that drive further than 50 m in 4 s are left out, because this is beyond the value range of the checkpoint. Fast driving is therefore missing in the training.
- There are no reasoning texts, so the chain-of-thought part of the model cannot be trained.

## Layout

```
recogdrive_ft/    library code
  data/           CARLA data, features, frame decoding, datasets (ReCogDrive and shared)
  augustus/       everything specific to AUGUstus
  model/          frozen VLM, VLM input, diffusion planner
  training/       ReCogDrive losses, training and validation loop, scheduler, checkpoints
  evaluation/     metrics, open-loop evaluation
scripts/          command-line tools, run from the project root
slurm/            sbatch files, submit from the project root
tests/            pytest tests, same subfolders as recogdrive_ft/
docs/             setup instructions
logs/             Slurm output (not tracked)
```

## Usage

Everything that needs the GPU or takes long runs through Slurm, only light checks run directly.

```bash
python3 -m pytest                           # tests
python3 -m scripts.<name> --help            # a command-line tool
sbatch slurm/train_town05.sbatch            # ReCogDrive training
sbatch slurm/train_augustus.sbatch          # AUGUstus measurement run
sbatch slurm/eval_finetuned.sbatch <best.pt>   # open-loop evaluation
python3 -m scripts.export_checkpoint --trained-checkpoint <best.pt> --output <best.ckpt>
```

`export_checkpoint` writes the format of the released planner, which the evaluation framework loads. A training run can be continued with `--resume <run>/last.pt`.

## Environments

Both use Python 3.10 and the system's PyTorch 2.7.0.

| Venv | For | Notes |
|------|-----|-------|
| `~/envs/recogdrive-ft` | ReCogDrive | transformers 4.45.2, diffusers 0.35.2; keep `huggingface-hub<1.0` and `diffusers<0.36` |
| `~/envs/augustus` | AUGUstus | `python -m venv --system-site-packages`, then `pip install -r requirements-augustus.txt` |

FlashAttention 2.8.3 is installed separately in `~/envs/flash-attn-addon` and only used with `FLASH=1`.

Checkpoints are loaded with `weights_only=True` and an allowlist, never with plain `weights_only=False`.

## Data and storage

Code lives in `~/projects/`. Videos, labels, model weights and run results are kept outside the repository (`/bulk/users/$USER/`, `/data/$USER/runs/`) and are not tracked.

Data facts that matter:

- Videos are 960x600 at 10 Hz. The Town05 curve data has the front camera only.
- The `ego.csv` pose is the rear axle in the map frame (x east, y north), yaw counter-clockwise from +x, unsmoothed; the vehicle centre is 1.5203 m ahead.
- The labels contain no traffic-light state and no navigation command, and there is no recovery data.
- The train/validation split key is `group_id` without the `_v1` suffix, because `Fahrt_NN` and `Fahrt_NN_v1` are the same route.
- The ReCogDrive planner normalises its targets itself, so the dataset must not do it.
