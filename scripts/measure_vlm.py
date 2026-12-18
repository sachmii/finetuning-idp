"""Measure time and GPU memory of the frozen VLM on real samples (Slurm job only).

Per sample: decode the front frame, cut tiles, build the prompt (CPU), then run
the VLM in batches of several sizes (GPU). Prints seconds per sample and peak
GPU memory, and checks whether the hidden states at the padding positions are
the same for different samples.

Usage (inside a Slurm job, from the project root):
    python3 -m scripts.measure_vlm --video-root ... --label-root ... --checkpoint ...
"""
import argparse
import random
import time
from pathlib import Path

import torch

from recogdrive_ft.dataset import (
    SPLIT_SEED,
    VAL_FRACTION,
    read_index,
    select_available,
    split_by_group,
)
from recogdrive_ft.driving_dataset import DrivingDataset
from recogdrive_ft.frames import read_frames, video_path
from recogdrive_ft.vlm import FrozenVlm
from recogdrive_ft.vlm_input import build_question, frame_to_pixel_values

FRAME_WIDTH, FRAME_HEIGHT = 960, 600


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="folder ReCogDrive-VLM-2B")
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def prepare_inputs(args: argparse.Namespace) -> tuple[list[torch.Tensor], list[str]]:
    """Pick random train samples and build tiles and question for each; print CPU timings."""
    train_rows, _ = split_by_group(select_available(read_index(args.video_root)), VAL_FRACTION, SPLIT_SEED)
    dataset = DrivingDataset(train_rows, args.label_root)
    chosen = random.Random(args.seed).sample(range(len(dataset)), args.num_samples)

    tiles_list, questions = [], []
    t_decode = t_tiles = 0.0
    for i in chosen:
        sample = dataset[i]
        row = dataset.rows[dataset.indices[i][0]]

        start = time.perf_counter()
        frame = read_frames(video_path(args.video_root, row, "front"), [sample["frame"]], FRAME_WIDTH, FRAME_HEIGHT)[0]
        t_decode += time.perf_counter() - start

        start = time.perf_counter()
        tiles_list.append(frame_to_pixel_values(frame))
        t_tiles += time.perf_counter() - start

        questions.append(build_question(sample["history"], sample["command"]))

    n = len(chosen)
    print(f"CPU per sample: decode one frame {t_decode / n:.3f} s, tiles {t_tiles / n:.3f} s")
    return tiles_list, questions


def time_batches(vlm: FrozenVlm, tiles_list: list[torch.Tensor], questions: list[str], batch_size: int) -> None:
    """Run all samples in batches of batch_size; print seconds per sample and peak GPU memory."""
    def run(start: int) -> None:
        vlm.encode(tiles_list[start:start + batch_size], questions[start:start + batch_size])

    run(0)                                    # warm-up, not timed
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    starts = range(0, len(questions) - batch_size + 1, batch_size)
    begin = time.perf_counter()
    for start in starts:
        run(start)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    done = len(starts) * batch_size
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"batch {batch_size:>2}: {elapsed / done:.3f} s per sample, peak GPU memory {peak:.1f} GiB ({done} samples)")


def check_padding(vlm: FrozenVlm, tiles_list: list[torch.Tensor], questions: list[str]) -> None:
    """Compare the hidden states at the padding positions of the first two samples."""
    hidden, mask = vlm.encode(tiles_list[:2], questions[:2])
    pads = (mask == 0).sum(dim=1).tolist()
    k = min(pads)
    diff = (hidden[0, :k].float() - hidden[1, :k].float()).abs().max().item()
    print(f"padding tokens of the two samples: {pads} of {mask.shape[1]}; "
          f"max |difference| of the hidden states at the first {k} padding positions: {diff:.4g}")


def main() -> None:
    """Prepare inputs, load the model, run the measurements."""
    args = parse_args()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    tiles_list, questions = prepare_inputs(args)

    start = time.perf_counter()
    vlm = FrozenVlm(args.checkpoint)
    print(f"model loaded in {time.perf_counter() - start:.1f} s, "
          f"GPU memory after loading {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    for batch_size in args.batch_sizes:
        time_batches(vlm, tiles_list, questions, batch_size)
    check_padding(vlm, tiles_list, questions)


if __name__ == "__main__":
    main()
