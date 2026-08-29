import numpy as np


def normalize_sar(image):
    """
    Normalize SAR image values to 0-1.
    """

    image = image.astype(np.float32)

    normalized = []

    for band in image:

        low = np.percentile(band, 2)
        high = np.percentile(band, 98)

        if high == low:
            result = np.zeros_like(band)
        else:
            result = (band - low) / (high - low)

        result = np.clip(result, 0, 1)

        normalized.append(result)

    return np.array(normalized, dtype=np.float32)


def sar_to_uint8(image):
    """
    Convert normalized SAR data from 0-1 to 0-255.
    """

    image = np.clip(image, 0, 1)

    return (image * 255).astype(np.uint8)