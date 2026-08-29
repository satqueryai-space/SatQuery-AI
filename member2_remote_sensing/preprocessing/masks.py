import numpy as np


def create_vegetation_mask(ndvi, threshold=0.3):
    """
    Pixels with NDVI above the threshold
    are classified as vegetation.
    """

    mask = ndvi > threshold

    return mask.astype(np.uint8)


def vegetation_percentage(mask):
    """
    Calculate the percentage of pixels
    classified as vegetation.
    """

    total_pixels = mask.size

    if total_pixels == 0:
        return 0.0

    vegetation_pixels = np.sum(mask)

    return (
        vegetation_pixels
        / total_pixels
        * 100
    )