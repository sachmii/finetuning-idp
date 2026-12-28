"""
Turn the stitched images and the prompt of one sample into the model inputs of AUGUstus.

The steps repeat TransfusionDataset.__getitem__ of the upstream code (AUGUstus_SFT,
model/dataset.py), so that training sees the inputs the model was trained with. Runs
with ~/envs/augustus; the module itself does not import transformers.
"""
from typing import Any

import numpy as np
from PIL import Image

SYSTEM_PROMPT = "You are a helpful assistant."
EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"
VIDEO_FPS = 2.0     # the four history images are 0.5 s apart


def video_metadata(num_frames: int) -> list[dict]:
    """
    Frame timing of the history images.

    Without it the processor assumes 24 frames per second and writes wrong timestamps
    into the text.
    """
    return [{
        "total_num_frames": num_frames,
        "fps": VIDEO_FPS,
        "duration": num_frames / VIDEO_FPS,
        "frames_indices": list(range(num_frames)),
    }]


def build_chat_text(processor: Any, frames: list[Image.Image], prompt: str) -> str:
    """
    Chat text of one sample: system prompt, then the images as a video and the prompt.

    The empty think block of the template is removed, as in the upstream training code.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": prompt}]},
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return text.replace(EMPTY_THINK_BLOCK, "")


def build_inputs(processor: Any, images: np.ndarray, prompt: str) -> dict:
    """
    Processor output for one sample, batch dimension included.

    :param images: uint8 array (4, 512, 2048, 3) from augustus_input.stitch_views
    :param prompt: from augustus_prompt.build_prompt
    """
    frames = [Image.fromarray(image) for image in images]
    inputs = processor(
        text=[build_chat_text(processor, frames, prompt)], videos=[frames],
        video_metadata=video_metadata(len(frames)), padding=True, return_tensors="pt",
    )
    return dict(inputs)
