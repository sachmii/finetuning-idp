"""
Inputs of the ReCogDrive VLM: image tiles, prompt and token layout. CPU only.

This copies the upstream behaviour (internvl_preprocess.py, recogdrive_features.py,
recogdrive_backbone.py), so that the planner sees the input it was trained with.
The only difference is that images and poses come from our own data.
"""
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode

from recogdrive_ft.data.dataset import Pose

IMAGE_SIZE = 448                 # tile edge in pixels
MAX_TILES = 12                   # max_num of upstream (without thumbnail)
NUM_IMAGE_TOKEN = 256            # tokens per tile: (448 / 14)^2 * 0.5^2
MAX_LENGTH = 2800                # the token sequence is always padded to this length
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"

NAVIGATION_COMMANDS = ("turn left", "go straight", "turn right")   # index = command

SYSTEM_MESSAGE = """
You are a vehicle trajectory prediction model for autonomous driving. Your task is to predict the ego vehicle's 4-second trajectory based on the following inputs: multi-view images from 8 cameras, ego vehicle states (position), and discrete navigation commands. The input provides a 2-second history, and your output should ensure a safe trajectory for the next 4 seconds. Your predictions must adhere to the following metrics:
1. **No at-fault Collisions (NC)**: Avoid collisions with other objects/vehicles.
2. **Drivable Area Compliance (DAC)**: Stay within the drivable area.
3. **Time to Collision (TTC)**: Maintain a safe distance from other vehicles.
4. **Ego Progress (EP)**: Ensure the ego vehicle moves forward without being stuck.
5. **Comfort (C)**: Avoid sharp turns and sudden decelerations.
6. **Driving Direction Compliance (DDC)**: Align with the intended driving direction.
For evaluation, use the **PDM Score**, which combines these metrics: **PDM Score** = NC * DAC * (5*TTC + 5*EP + 2*C + 0*DDC) / 12.
Your predictions will be evaluated through a non-reactive 4-second simulation with an LQR controller and background actors following their recorded trajectories. The better your predictions, the higher your score.
"""

SYSTEM_TEMPLATE = "<|im_start|>system\n{system_message}"
ROLE_USER = "<|im_start|>user\n"
ROLE_ASSISTANT = "<|im_start|>assistant\n"
SEP = "<|im_end|>\n"

OUTPUT_REQUIREMENTS = (
    "\nOutput requirements:\n- Predict 8 future trajectory points\n"
    "- Each point format: (x:float, y:float, heading:float)\n"
    "- Use [PT, ...] to encapsulate the trajectory\n"
    "- Maintain numerical precision to 2 decimal places"
)


def build_transform(input_size: int) -> T.Compose:
    """Build the transform that resizes a tile, converts it to a tensor and normalises it (ImageNet)."""
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(
    aspect_ratio: float, target_ratios: list[tuple[int, int]], width: int, height: int, image_size: int
) -> tuple[int, int]:
    """Choose the tile grid closest to the image ratio; on a tie take the larger one if the image is big enough."""
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(
    image: Image.Image, min_num: int = 1, max_num: int = MAX_TILES,
    image_size: int = IMAGE_SIZE, use_thumbnail: bool = True,
) -> list[Image.Image]:
    """
    Cut an image into square tiles on a grid that fits its aspect ratio.

    With more than one tile a thumbnail of the whole image is added, so a 960x600
    image gives 3x2 tiles plus 1 = 7.
    """
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    columns, rows = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    resized = image.resize((image_size * columns, image_size * rows))
    tiles = []
    for k in range(columns * rows):
        left = (k % columns) * image_size
        top = (k // columns) * image_size
        tiles.append(resized.crop((left, top, left + image_size, top + image_size)))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def frame_to_pixel_values(frame: np.ndarray) -> torch.Tensor:
    """
    Turn an RGB frame into the input tensor of the vision tower.

    :param frame: uint8 array (height, width, 3)
    :return: float32 tensor (tiles, 3, 448, 448)
    """
    transform = build_transform(IMAGE_SIZE)
    tiles = dynamic_preprocess(Image.fromarray(frame), max_num=MAX_TILES, image_size=IMAGE_SIZE, use_thumbnail=True)
    return torch.stack([transform(tile) for tile in tiles])


def format_number(n: float, decimal_places: int = 2) -> str:
    """Format like the upstream prompt: signed, 2 decimals, "0.0" if the magnitude rounds to 0.01 or less."""
    return f"{n:+.{decimal_places}f}" if abs(round(n, decimal_places)) > 1e-2 else "0.0"


def build_question(history: list[Pose], command: int) -> str:
    """
    Build the question of one sample from the pose history and the command.

    :param history: 4 poses (x, y, yaw), oldest first
    :param command: 0 = left, 1 = straight, 2 = right
    :return: text with exactly one "<image>" placeholder
    :raises ValueError: if command is not 0, 1 or 2
    """
    if command not in (0, 1, 2):
        raise ValueError(f"command must be 0, 1 or 2, got {command}")
    last = len(history) - 1
    history_str = " ".join(
        f"   - t-{last - i}: ({format_number(x)}, {format_number(y)}, {format_number(yaw)})"
        for i, (x, y, yaw) in enumerate(history)
    )
    prompt = (
        "<image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:\n"
        "1. Visual perception from front camera view\n"
        f"2. Historical motion context (last 4 timesteps):{history_str}\n"
        f"3. Active navigation command: [{NAVIGATION_COMMANDS[command].upper()}]"
    )
    return prompt + OUTPUT_REQUIREMENTS


def build_query(question: str, num_tiles: int) -> str:
    """
    Wrap a question into the chat template and expand the image placeholder.

    "<image>" is replaced by <img>, num_tiles * 256 context tokens and </img>.

    :param question: text with one "<image>" placeholder
    :param num_tiles: number of image tiles
    :return: the text for the tokenizer
    """
    system_prompt = SYSTEM_TEMPLATE.format(system_message=SYSTEM_MESSAGE)
    query = system_prompt + SEP + ROLE_USER + question + SEP + ROLE_ASSISTANT
    image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * NUM_IMAGE_TOKEN * num_tiles + IMG_END_TOKEN
    return query.replace("<image>", image_tokens, 1)
