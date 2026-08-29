import numpy as np


def replace_nodata(image, nodata_value=None):

    image = image.astype(np.float32)

    if nodata_value is None:
        return image

    mask = image == nodata_value

    image[mask] = np.nan

    return image


def fill_nan(image, value=0.0):

    return np.nan_to_num(
        image,
        nan=value
    )