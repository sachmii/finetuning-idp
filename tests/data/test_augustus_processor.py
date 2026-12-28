"""Tests for recogdrive_ft.data.augustus_processor, with a stand-in for the processor."""
import numpy as np
from PIL import Image

from recogdrive_ft.data import augustus_processor


class FakeProcessor:
    """Records how it is called."""

    def apply_chat_template(self, messages: list, **kwargs) -> str:
        self.messages, self.template_kwargs = messages, kwargs
        return "start<think>\n\n</think>\n\nend"

    def __call__(self, **kwargs) -> dict:
        self.call_kwargs = kwargs
        return {"input_ids": "ids"}


def test_chat_text_has_both_messages_and_no_think_block() -> None:
    processor, frames = FakeProcessor(), [Image.new("RGB", (4, 2))]

    text = augustus_processor.build_chat_text(processor, frames, "drive")

    assert text == "startend"
    assert [message["role"] for message in processor.messages] == ["system", "user"]
    assert processor.messages[0]["content"] == augustus_processor.SYSTEM_PROMPT
    assert processor.messages[1]["content"] == [
        {"type": "video", "video": frames}, {"type": "text", "text": "drive"},
    ]
    assert processor.template_kwargs == {
        "tokenize": False, "add_generation_prompt": True, "enable_thinking": False,
    }


def test_processor_gets_text_and_four_images() -> None:
    processor = FakeProcessor()

    inputs = augustus_processor.build_inputs(processor, np.zeros((4, 2, 8, 3), np.uint8), "drive")

    assert inputs == {"input_ids": "ids"}
    call = processor.call_kwargs
    assert call["text"] == ["startend"]
    (frames,) = call["videos"]
    assert [frame.size for frame in frames] == [(8, 2)] * 4
    assert call["video_metadata"] == augustus_processor.video_metadata(4)
    assert call["padding"] is True and call["return_tensors"] == "pt"
