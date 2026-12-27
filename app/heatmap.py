"""Draw which areas of the face moved the score (see ClipPredictor.area_influence).

This is a rough hint only. We compared it with the true effect of each area, found by
pasting the original photo's pixels back into a fake: the rank correlation was 0.24 for
face swaps and 0.39 for inpainting. Blurring areas instead gave 0.09 and 0.40, and made
nearly every area look 'real', because blur itself looks fake to the model.
"""
import numpy as np
from matplotlib import colormaps
from PIL import Image


def overlay(crop, changes):
    """Orange = pushed towards fake, purple = pushed towards real."""
    strength = changes / max(np.abs(changes).max(), 1e-6)
    smooth = Image.fromarray(strength.astype(np.float32)).resize(crop.size, Image.BICUBIC)
    values = np.clip(np.asarray(smooth), -1, 1)
    colour = colormaps["PuOr_r"](values / 2 + 0.5)[..., :3] * 255
    opacity = (0.65 * np.abs(values))[..., None]
    mixed = np.asarray(crop, float) * (1 - opacity) + colour * opacity
    return Image.fromarray(mixed.astype(np.uint8))
