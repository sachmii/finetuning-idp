"""The frozen InternVL backbone of ReCogDrive: tiles + prompt in, hidden states out.

Mirrors RecogDriveBackbone.forward of the upstream repo (recogdrive_backbone.py):
the same model loading, the same left padding to 2800 tokens, the same position
ids, and the last hidden state as output. Needs a GPU, so it runs only inside
Slurm jobs. transformers is imported inside __init__ so that the CPU-only parts
of this package (and their tests) work without it.
"""
from pathlib import Path

import torch

from recogdrive_ft.vlm_input import (
    IMG_CONTEXT_TOKEN,
    MAX_LENGTH,
    SYSTEM_MESSAGE,
    build_query,
)


class FrozenVlm:
    """InternVL-2B in bfloat16, in eval mode, without gradients."""

    def __init__(self, checkpoint_path: Path, device: str = "cuda", use_flash_attn: bool = True) -> None:
        """
        Load model and tokenizer.

        :param checkpoint_path: folder ReCogDrive-VLM-2B (contains the modeling code)
        :param device: where to put the model
        :param use_flash_attn: upstream default; the model code falls back to plain
            attention if the flash_attn package is missing (it is missing in our venv)
        """
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(
            str(checkpoint_path),
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            use_flash_attn=use_flash_attn,
            device_map=device,
        ).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(checkpoint_path), trust_remote_code=True, use_fast=False
        )
        self.tokenizer.padding_side = "left"
        self.model.system_message = SYSTEM_MESSAGE
        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

    @torch.no_grad()
    def encode(
        self, pixel_values: list[torch.Tensor], questions: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run the backbone on a batch.

        :param pixel_values: one tensor (tiles, 3, 448, 448) per sample
        :param questions: one question per sample, see vlm_input.build_question
        :return: (last hidden state of shape (batch, 2800, 1536) in bfloat16,
                  attention mask of shape (batch, 2800); 0 marks the left padding)
        """
        if len(pixel_values) != len(questions):
            raise ValueError("need one pixel_values tensor per question")

        queries = [build_query(q, pv.shape[0]) for q, pv in zip(questions, pixel_values)]
        model_inputs = self.tokenizer(
            queries, return_tensors="pt", padding="max_length", max_length=MAX_LENGTH
        )
        input_ids = model_inputs["input_ids"].to(self.device)
        attention_mask = model_inputs["attention_mask"].to(self.device)

        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)

        all_tiles = torch.cat(pixel_values, dim=0).to(self.device, torch.bfloat16)
        image_flags = torch.ones(all_tiles.shape[0], dtype=torch.long)

        outputs = self.model(
            pixel_values=all_tiles,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            image_flags=image_flags,
            output_hidden_states=True,
            return_dict=True,
        )
        return outputs.hidden_states[-1], attention_mask
