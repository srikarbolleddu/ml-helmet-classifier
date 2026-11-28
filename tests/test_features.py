import base64
import io

import numpy as np
import pytest
from PIL import Image

from app.features import (
    IMAGE_SIZE,
    Box,
    InvalidImageError,
    center_square,
    crop_head,
    decode_data_url,
    square_crop_box,
    to_array,
)


def test_square_crop_box_is_square_and_centred_with_context():
    left, top, right, bottom = square_crop_box(Box(0.4, 0.4, 0.1, 0.2), 100, 100, context=0.25)

    assert right - left == bottom - top == 30  # the box's longer side (20px) plus 25% each way
    assert (left + right) / 2 == 45 and (top + bottom) / 2 == 50


def test_crop_head_pads_boxes_at_the_edge():
    image = Image.new("RGB", (100, 100), (255, 255, 255))

    crop = crop_head(image, Box(0.0, 0.0, 0.2, 0.2))

    assert crop.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert crop.getpixel((0, 0)) == (0, 0, 0)  # outside the photo: black padding
    assert crop.getpixel((IMAGE_SIZE - 1, IMAGE_SIZE - 1)) == (255, 255, 255)


def test_center_square_crops_the_middle():
    image = Image.new("RGB", (300, 100), (0, 0, 0))
    image.paste((255, 0, 0), (100, 0, 200, 100))

    square = center_square(image)

    assert square.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert square.getpixel((1, 1)) == (255, 0, 0)


def test_to_array_normalises_like_imagenet():
    array = to_array(Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (124, 116, 104)))

    assert array.shape == (3, IMAGE_SIZE, IMAGE_SIZE) and array.dtype == np.float32
    assert np.allclose(array.mean(axis=(1, 2)), 0, atol=0.01)  # the ImageNet mean colour -> 0


def _data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    mime = "png" if fmt == "PNG" else "jpeg"
    return f"data:image/{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def test_decode_data_url_round_trips():
    decoded = decode_data_url(_data_url(Image.new("RGB", (40, 30))), 10_000)

    assert decoded.size == (40, 30)


def test_decode_data_url_enforces_byte_limit():
    with pytest.raises(InvalidImageError, match="too large"):
        decode_data_url(_data_url(Image.new("RGB", (200, 200))), 100)


def test_decode_data_url_rejects_other_formats():
    with pytest.raises(InvalidImageError):
        decode_data_url(_data_url(Image.new("RGB", (40, 40)), "GIF").replace("jpeg", "png"), 10_000)
