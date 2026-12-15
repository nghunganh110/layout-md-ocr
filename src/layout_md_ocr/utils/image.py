"""Image padding helpers for patch-aligned VLM inputs (e.g. Qwen2.5-VL 28px grid)."""

from __future__ import annotations

import math

from PIL import Image


def pad_to_multiple_of_28(image: Image.Image) -> Image.Image:
    """Pad an image on a white canvas so both width and height are >= 28 and multiples of 28."""
    width, height = image.size
    new_width = max(28, math.ceil(width / 28) * 28)
    new_height = max(28, math.ceil(height / 28) * 28)

    if (width, height) == (new_width, new_height):
        return image

    padded = Image.new("RGB", (new_width, new_height), (255, 255, 255))
    padded.paste(image, (0, 0))
    return padded
