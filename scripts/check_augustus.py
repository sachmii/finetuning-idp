"""
Run the AUGUstus SFT checkpoint once forward and backward on real samples and report
loss, time and peak GPU memory. No optimizer step is made and nothing is saved.
"""
import argparse
import json
import time
from pathlib import Path

from recogdrive_ft.augustus import samples
from recogdrive_ft.augustus.model import load_model
from recogdrive_ft.data import dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="copied AUGUstus folder")
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    import torch

    model = load_model(args.model)
    from model.dataset import TransfusionCollator     # importable after load_model

    processor = model.processor

    rows = dataset.drop_broken(dataset.select_available(dataset.read_index(args.video_root)))
    rig = json.loads((args.video_root / "rig.json").read_text())["munich2drive_stage3"]["views"]
    template = (args.model / "source/AUGUstus_SFT/prompts/default.txt").read_text()
    data = samples.AugustusDataset(
        rows[:20], args.video_root, args.label_root, rig, processor, template)
    collate = TransfusionCollator(processor, traj_token=8, action_dim=3)
    step = max(1, len(data) // args.batch_size)
    batch = collate([data[i * step] for i in range(args.batch_size)])
    batch = {name: value.cuda() for name, value in batch.items()}

    total = sum(p.numel() for p in model.parameters())
    print(f"parameters: {total / 1e9:.2f} B, weights on GPU: "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    model.train()
    for name in ("as loaded", "all parameters"):
        if name == "all parameters":
            model.requires_grad_(True)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**batch)
            output.loss.backward()
        except torch.cuda.OutOfMemoryError as error:
            print(f"{name}: out of memory ({error})")
            continue
        torch.cuda.synchronize()
        with_grad = sum(p.numel() for p in model.parameters() if p.grad is not None)
        print(f"{name}: trainable {trainable / 1e6:.1f} M, with gradient {with_grad / 1e6:.1f} M, "
              f"loss {output.loss.item():.4f} (diffusion {output.diffusion_loss.item():.4f}, "
              f"text {output.lm_loss.item():.4f}), {time.perf_counter() - start:.1f} s, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
