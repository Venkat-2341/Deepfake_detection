"""Give every image the same history, so only the content can differ.

DFF fakes were squashed to 512x512 and saved as JPEG. We send real photos
through the same steps, then restore the original proportions of both.
"""
import io

import numpy as np
from PIL import Image


def generator_round_trip(image, size, tables):
    """What happened to the fakes: squash to a square, then save as JPEG."""
    buffer = io.BytesIO()
    image.resize((size, size), Image.BICUBIC).save(buffer, "JPEG", qtables=tables, subsampling="4:2:0")
    return Image.open(buffer).convert("RGB")


def standardise(image, target_size, already_round_tripped, config):
    """Return an RGB image with its natural proportions.

    target_size: (width, height) of the photo this image comes from.
    """
    image = image.convert("RGB")
    if not already_round_tripped:
        image = generator_round_trip(image, config["generator_size"],
                                     config["generator_jpeg_tables"])
    return image.resize(tuple(target_size), Image.BICUBIC)


def as_saved_crop(crop, config):
    """The crop exactly as crop_faces.py stores it. CLIP notices even this mild JPEG step."""
    buffer = io.BytesIO()
    crop.save(buffer, "JPEG", quality=config["output_jpeg_quality"], subsampling="4:4:4")
    return Image.open(buffer).convert("RGB")


def colourfulness(image):
    """Average gap between the strongest and weakest channel; near 0 = grayscale."""
    pixels = np.asarray(image.resize((64, 64), Image.BOX), np.int16)
    return float((pixels.max(axis=2) - pixels.min(axis=2)).mean())


def letterbox(image, size):
    """Fit into a size x size canvas without distortion. Returns canvas and scale."""
    scale = size / max(image.size)
    width, height = (max(1, round(side * scale)) for side in image.size)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(image.resize((width, height), Image.BILINEAR))
    return canvas, scale


def square_crop_box(face, image_size, scale):
    """Square around a face, moved or shrunk to stay inside the image (no padding,
    because padding would itself be a clue)."""
    x1, y1, x2, y2 = face
    width, height = image_size
    side = int(min(scale * max(x2 - x1, y2 - y1), width, height))
    left = int(min(max((x1 + x2) / 2 - side / 2, 0), width - side))
    top = int(min(max((y1 + y2) / 2 - side / 2, 0), height - side))
    return left, top, left + side, top + side
