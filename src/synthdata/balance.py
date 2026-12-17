"""Meeting 1: the two classical ways to add Egyptian Mau training examples.

Both functions are yours to write; `uv run synth-train --method oversample` or
`--method augment` uses them.
"""

import os
import random

from PIL import Image
from torchvision import transforms


def oversample(
    minority_photos: list[str], budget: int, rng: random.Random
) -> list[str]:
    """Choose which Egyptian Mau training photos to repeat.

    Return a list of exactly `budget` names taken from `minority_photos`; names
    may repeat. Repeat the photos as evenly as possible and use `rng` for every
    random choice, so a run can be reproduced from its seed.
    """
    if not minority_photos or budget <= 0:
        return []
    q, r = divmod(budget, len(minority_photos))
    chosen = list(minority_photos) * q
    if r > 0:
        chosen.extend(rng.sample(minority_photos, r))
    rng.shuffle(chosen)
    return chosen


AUGMENT_TRANSFORMS = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    ]
)

AUGMENT_STRONG_TRANSFORMS = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=35),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.6),
        transforms.RandomResizedCrop(256, scale=(0.7, 1.0)),
    ]
)


def augment(image: Image.Image) -> Image.Image:
    """Return a randomly transformed copy of one Egyptian Mau training photo.

    The training script calls this every time an added copy is loaded, so each
    epoch sees a new variant. Set ``SYNTH_AUGMENT_VARIANT=strong`` to select the
    stronger augmentation variant used by ``m1-augment-strong``.
    """
    if os.environ.get("SYNTH_AUGMENT_VARIANT", "standard").lower() == "strong":
        return AUGMENT_STRONG_TRANSFORMS(image)
    return AUGMENT_TRANSFORMS(image)
