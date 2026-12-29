"""Load the AUGUstus SFT checkpoint with upstream's code."""
import os
import sys
from pathlib import Path


def load_model(root: Path, device: str = "cuda"):
    """
    Load the model from the copied AUGUstus folder, in evaluation mode.

    Vision and language model come frozen. Afterwards upstream's packages (model,
    test_qwen3p5) can be imported.

    :param root: folder with source/, checkpoints/ and backbone/
    :raises ValueError: if the checkpoint does not fit the model code
    """
    code = root / "source/AUGUstus_SFT"
    checkpoint = root / "checkpoints/SFT"
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        QWEN35_2B_PATH=str(root / "backbone"), CHECKPOINT=str(checkpoint),
        AUGUSTUS_CODE_ROOT=str(code), AUGUSTUS_DATA_ROOT="/nonexistent",
        NAVSIM_EXP_ROOT="/nonexistent")
    sys.path.insert(0, str(code))
    from model.model_qwen3p5 import TransfusionQwen3p5
    from model.utils import load_config
    from test_qwen3p5 import load_model as upstream_load

    # upstream only logs keys that do not match, here they stop the job
    original = TransfusionQwen3p5.load_state_dict

    def strict(model, state, *args, **kwargs):
        result = original(model, state, *args, **kwargs)
        if result.missing_keys or result.unexpected_keys:
            raise ValueError(f"checkpoint does not match: missing {result.missing_keys[:5]}, "
                             f"unexpected {result.unexpected_keys[:5]}")
        return result

    TransfusionQwen3p5.load_state_dict = strict
    try:
        model = upstream_load(load_config(str(checkpoint / "config.yaml")), str(checkpoint), device=device)
    finally:
        TransfusionQwen3p5.load_state_dict = original
    model.processor.video_processor.do_sample_frames = False      # our frames are already sampled
    return model
