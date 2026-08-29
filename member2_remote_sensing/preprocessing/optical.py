import numpy as np


def normalize_band(band):

    band = band.astype(np.float32)

    valid_pixels = band[
        np.isfinite(band)
    ]

    if valid_pixels.size == 0:
        return np.zeros_like(band)

    low = np.percentile(
        valid_pixels,
        2
    )

    high = np.percentile(
        valid_pixels,
        98
    )

    if high <= low:
        return np.zeros_like(band)

    band = (
        band - low
    ) / (
        high - low
    )

    band = np.clip(
        band,
        0,
        1
    )

    return np.nan_to_num(
        band,
        nan=0.0
    )

def normalize_optical(image):
    """
    Normalize all optical bands.
    Input shape:
        (bands, height, width)

    Output:
        normalized image in range 0-1
    """

    normalized = []

    for band in image:
        normalized.append(normalize_band(band))

    return np.array(normalized, dtype=np.float32)


def create_rgb(image):
    """
    Create RGB image from first 3 bands.

    Input:
        (bands, height, width)

    Output:
        (height, width, 3)
    """

    if image.shape[0] < 3:
        raise ValueError(
            "At least 3 bands are required for RGB."
        )

    rgb = image[:3]

    rgb = np.transpose(rgb, (1, 2, 0))

    return rgb