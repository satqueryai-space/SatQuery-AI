import numpy as np
from preprocessing.band_mapping import get_band


def calculate_ndvi(image, red_band, nir_band):
    """
    NDVI = (NIR - RED) / (NIR + RED)
    """

    red = get_band(image, red_band).astype(np.float32)
    nir = get_band(image, nir_band).astype(np.float32)

    denominator = nir + red

    ndvi = np.divide(
        nir - red,
        denominator,
        out=np.zeros_like(nir),
        where=denominator != 0
    )

    return np.clip(ndvi, -1, 1)