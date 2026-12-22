"""Combine single samples into one batch of tensors."""
from typing import Any

import torch


def collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Stack the fields of B samples into one batch, keeping their order.

    The values are not normalised, because the planner normalises the target itself.
    You can assume that all samples have the same number of poses and the same image shape.

    :param samples: B >= 1 sample dicts with images and questions
    :return: dict with float32 "history" (B, 4, 3), "future" (B, 8, 3) and "status" (B, 8),
             int64 "command" and "t" (B,), bool "future_out_of_range" (B, 8),
             "pixel_values" (B, tiles, 3, H, W) and the lists "stem" and "question"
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

