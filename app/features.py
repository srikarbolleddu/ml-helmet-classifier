"""Image preprocessing shared by training and the live API, so the two can never drift apart.

The model classifies one *head*: is this worker wearing a hard hat? Training crops come from the
labelled head and helmet boxes in construction-site photos; at serving time the browser sends an
already-square photo, which gets the same resize and normalisation.
"""

from __future__ import annotations

import base64
import binascii
import io
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_SIZE = 112
# ImageNet statistics: VGG16's convolutional layers were trained on images normalised with them.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

LABELS = ("Hard hat", "No hard hat")  # index 1 is the positive class: a safety violation
# Extra margin around a labelled box, as a fraction of its size: a little shoulder and background
# makes crops look like the close-up photos people upload.
CONTEXT = 0.25
MIN_BOX_PX = 12  # smaller boxes are a handful of pixels: unreadable even to a person

MAX_DECODED_SIDE = 4096
_DATA_URL = re.compile(r"^data:image/(jpeg|png);base64,(?P<data>[A-Za-z0-9+/=\s]+)$")


class InvalidImageError(ValueError):
    """The request's image can't be used. The message is safe to show to the caller."""


@dataclass(frozen=True)
class Box:
    """A labelled box in normalised [x, y, width, height] form (top-left origin)."""

    x: float
    y: float
    w: float
    h: float


def square_crop_box(box: Box, width: int, height: int, context: float = CONTEXT) -> tuple:
    """Pixel (left, top, right, bottom) of a square around `box` with `context` margin.

    The square may extend past the photo's edges; `crop_head` pads those parts.
    """
    cx = (box.x + box.w / 2) * width
    cy = (box.y + box.h / 2) * height
    side = max(box.w * width, box.h * height) * (1 + 2 * context)
    half = side / 2
    return (round(cx - half), round(cy - half), round(cx + half), round(cy + half))


def crop_head(image: Image.Image, box: Box) -> Image.Image:
    """Square crop around a labelled head or helmet, resized to the model's input size."""
    rgb = image.convert("RGB")
    # PIL pads out-of-bounds regions with black, which the model also sees on uploads with borders.
    return rgb.crop(square_crop_box(box, *rgb.size)).resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
    )


def center_square(image: Image.Image) -> Image.Image:
    """Center-crop an uploaded photo to a square and resize it, as the demo's browser code does."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return rgb.crop((left, top, left + side, top + side)).resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
    )


def to_array(image: Image.Image) -> np.ndarray:
    """(3, H, W) float32, ImageNet-normalised: exactly what the model's input layer expects."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return ((pixels - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def decode_data_url(value: str, max_bytes: int) -> Image.Image:
    """Parse a `data:image/...;base64,` URL, refusing anything that isn't a sane photo."""
    match = _DATA_URL.match(value.strip())
    if not match:
        raise InvalidImageError("Send a JPEG or PNG image as a data URL.")
    try:
        raw = base64.b64decode(match["data"], validate=False)
    except (binascii.Error, ValueError) as error:
        raise InvalidImageError("The image data isn't valid base64.") from error
    if len(raw) > max_bytes:
        raise InvalidImageError("The image is too large.")
    try:
        image = Image.open(io.BytesIO(raw))
        # Check dimensions from the header *before* decoding pixels (decompression bombs).
        if max(image.size) > MAX_DECODED_SIDE or min(image.size) < 16:
            raise InvalidImageError("The image must be between 16 and 4096 pixels on each side.")
        if image.format not in {"JPEG", "PNG"}:
            raise InvalidImageError("Send a JPEG or PNG image.")
        image.load()
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidImageError("The image couldn't be read.") from error
    return image


def preprocess_upload(value: str, max_bytes: int) -> tuple[Image.Image, np.ndarray]:
    """Decode a request image and return the model-sized square plus its input array."""
    square = center_square(decode_data_url(value, max_bytes))
    return square, to_array(square)
