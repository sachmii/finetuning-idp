"""Model input of the frozen ReCogDrive VLM: image tiles, prompt and token layout.

CPU only, no transformers needed. Everything here copies the behaviour of the
upstream code so that the planner sees the same input it was trained with:
  - tiles:  navsim/agents/recogdrive/utils/internvl_preprocess.py (without decord)
  - prompt: navsim/agents/recogdrive/recogdrive_features.py and recogdrive_backbone.py
The differences to upstream are only that the image comes as an array (decoded
from our mp4) instead of a file path, and that the history/command come from our
own sample dict.
"""
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode

from recogdrive_ft.dataset import Pose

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
    """Resize a PIL tile to input_size x input_size, make a tensor, normalise with ImageNet statistics."""
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(
    aspect_ratio: float, target_ratios: list[tuple[int, int]], width: int, height: int, image_size: int
) -> tuple[int, int]:
    """Pick the tile grid (columns, rows) whose ratio is closest to the image's; ties go to the bigger grid if the image is big enough."""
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
    Cut an image into square tiles on a grid that fits its aspect ratio, plus a thumbnail.

    A 960x600 image (ratio 1.6) gets a 3x2 grid = 6 tiles of 448x448 plus one
    thumbnail of the whole image = 7 tiles. The thumbnail is only added if there
    is more than one tile.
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
    Turn one decoded RGB frame into the tensor the vision tower expects.

    :param frame: uint8 array of shape (height, width, 3)
    :return: float32 tensor of shape (number of tiles, 3, 448, 448); 7 tiles for 960x600
    """
    transform = build_transform(IMAGE_SIZE)
    tiles = dynamic_preprocess(Image.fromarray(frame), max_num=MAX_TILES, image_size=IMAGE_SIZE, use_thumbnail=True)
    return torch.stack([transform(tile) for tile in tiles])


def format_number(n: float, decimal_places: int = 2) -> str:
    """Format a number as in the upstream prompt: signed with 2 decimals, but "0.0" if its magnitude rounds to 0.01 or less."""
    return f"{n:+.{decimal_places}f}" if abs(round(n, decimal_places)) > 1e-2 else "0.0"


def build_question(history: list[Pose], command: int) -> str:
    """
    Build the user question of one sample: image placeholder, the 4 history poses
    and the navigation command, followed by the output requirements.

    :param history: 4 poses (x, y, yaw), oldest first
    :param command: 0 = turn left, 1 = go straight, 2 = turn right
    :return: the question text, containing exactly one "<image>" placeholder
    :raises ValueError: if the command is not 0, 1 or 2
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

    The result is system message, user question, and the opening of the assistant
    turn. The single "<image>" becomes <img> + num_tiles * 256 context tokens + </img>.

    :param question: text containing one "<image>" placeholder
    :param num_tiles: number of tiles of the image (7 for a 960x600 frame)
    :return: the text that goes into the tokenizer
    """
    system_prompt = SYSTEM_TEMPLATE.format(system_message=SYSTEM_MESSAGE)
    query = system_prompt + SEP + ROLE_USER + question + SEP + ROLE_ASSISTANT
    image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * NUM_IMAGE_TOKEN * num_tiles + IMG_END_TOKEN
    return query.replace("<image>", image_tokens, 1)
