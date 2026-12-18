"""Turn a list of samples into one batch of tensors.

The DataLoader calls collate with `batch_size` sample dicts (one per
`dataset[i]`) and passes the result to the training step. A sample here is a
dict as returned by DrivingDataset.__getitem__, plus the two image keys
"pixel_values" and "question" (added by the image stage).
"""
from typing import Any

import torch


def collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Stack the fields of B samples into batched tensors.

    The result has the keys (B = len(samples), sample order is kept)
      "history":             float32 tensor (B, 4, 3)
      "future":              float32 tensor (B, 8, 3)
      "status":              float32 tensor (B, 8)
      "command":             int64 tensor (B,)
      "t":                   int64 tensor (B,)
      "future_out_of_range": bool tensor (B, 8)
      "pixel_values":        tensor (B, tiles, 3, H, W), the sample tensors stacked
                             (keeps their dtype)
      "stem":                list of B str
      "question":            list of B str
    The values are NOT normalised: the planner normalises the target itself.

    You can assume all samples have the same number of poses and the same image shape.

    :param samples: B sample dicts, B >= 1
    :return: the batch dict
    :raises ValueError: if samples is empty
    """
    if not samples:
        raise ValueError("Samples list is empty")
    
    history = torch.tensor([s["history"] for s in samples], dtype=torch.float32)
    future = torch.tensor([s["future"] for s in samples], dtype=torch.float32)
    status = torch.tensor([s["status"] for s in samples], dtype=torch.float32)
    command = torch.tensor([s["command"] for s in samples], dtype=torch.int64)
    t = torch.tensor([s["t"] for s in samples], dtype=torch.int64)
    future_out_of_range = torch.tensor([s["future_out_of_range"] for s in samples], dtype=torch.bool)
    pixel_values = torch.stack([s["pixel_values"] for s in samples])
    stem = [s["stem"] for s in samples]
    question = [s["question"] for s in samples]

    return {
        "history": history,
        "future": future,
        "status": status,
        "command": command,
        "t": t,
        "future_out_of_range": future_out_of_range,
        "pixel_values": pixel_values,
        "stem": stem,
        "question": question
    }

