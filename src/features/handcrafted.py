"""Hand-made features for models 1 and 2 (158 numbers per face).

spectrum : how much energy the image has at each level of detail (FFT).
           Generators often leave too much or too little fine detail.
texture  : local binary patterns, a histogram of tiny brightness patterns.
noise    : statistics of what remains after blurring is subtracted. Cameras
           leave natural noise; generators leave something different.
"""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from src.config import PROCESSED

SPECTRUM_BINS = 80
LBP_SCALES = [(8, 1), (16, 2), (24, 3)]   # (neighbours, radius)


def spectrum(gray):
    """Average log power in rings from coarse (centre) to fine (edge) detail."""
    window = np.outer(np.hanning(gray.shape[0]), np.hanning(gray.shape[1]))
    power = np.abs(np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * window))) ** 2
    y, x = np.indices(gray.shape)
    centre = gray.shape[0] // 2
    radius = np.hypot(x - centre, y - centre)
    ring = np.minimum((radius / centre * SPECTRUM_BINS).astype(int), SPECTRUM_BINS)
    total = np.bincount(ring.ravel(), np.log(power + 1e-8).ravel(), SPECTRUM_BINS + 1)
    count = np.bincount(ring.ravel(), minlength=SPECTRUM_BINS + 1)
    return (total / count)[:SPECTRUM_BINS]        # corners beyond the last ring are ignored


def texture(gray):
    histograms = []
    for neighbours, radius in LBP_SCALES:
        codes = local_binary_pattern(gray.astype(np.uint8), neighbours, radius, "uniform")
        histograms.append(np.bincount(codes.astype(int).ravel(), minlength=neighbours + 2) / codes.size)
    return np.concatenate(histograms)


def noise(rgb):
    """Std, skew-like and tail-like statistics of the residual, plus channel links."""
    values = []
    for sigma in (0.8, 1.6):
        residual = rgb - cv2.GaussianBlur(rgb, (0, 0), sigma)
        flat = residual.reshape(-1, 3)
        std = flat.std(axis=0) + 1e-6
        scaled = (flat - flat.mean(axis=0)) / std
        links = np.corrcoef(flat.T + np.random.default_rng(0).normal(0, 1e-6, flat.T.shape))
        values += [np.log(std), (scaled ** 3).mean(axis=0), np.log((scaled ** 4).mean(axis=0) + 1e-6),
                   links[np.triu_indices(3, 1)]]
    return np.concatenate(values)


GROUPS = {"spectrum": SPECTRUM_BINS, "texture": sum(n + 2 for n, _ in LBP_SCALES), "noise": 24}


def describe_image(rgb):
    """All features of one uint8 RGB face crop."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.concatenate([spectrum(gray), texture(gray), noise(rgb.astype(np.float32))]).astype(np.float32)


def describe_images(images):
    return np.stack([describe_image(np.asarray(image.convert("RGB"))) for image in images])


def extract(file):
    cv2.setNumThreads(1)
    return describe_image(cv2.cvtColor(cv2.imread(str(PROCESSED / "faces" / file)), cv2.COLOR_BGR2RGB))


def extract_all(files, workers=24):
    with ProcessPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(extract, files, chunksize=100)))


def group_columns(name):
    """Column positions of one feature group."""
    start = 0
    for group, size in GROUPS.items():
        if group == name:
            return list(range(start, start + size))
        start += size
    raise ValueError(name)
