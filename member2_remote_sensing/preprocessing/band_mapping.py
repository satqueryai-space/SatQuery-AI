import numpy as np


SENTINEL2_BANDS = {
    "BLUE": "B02",
    "GREEN": "B03",
    "RED": "B04",
    "NIR": "B08"
}


def get_band(image, band_number):

    index = band_number - 1

    if index < 0 or index >= image.shape[0]:
        raise ValueError(
            f"Band {band_number} does not exist. "
            f"Image has {image.shape[0]} bands."
        )

    return image[index]


def create_rgb(
    image,
    red_band,
    green_band,
    blue_band
):

    red = get_band(
        image,
        red_band
    )

    green = get_band(
        image,
        green_band
    )

    blue = get_band(
        image,
        blue_band
    )

    return np.stack(
        [red, green, blue],
        axis=0
    )


def create_ndvi(
    image,
    red_band,
    nir_band
):

    red = get_band(
        image,
        red_band
    ).astype(np.float32)

    nir = get_band(
        image,
        nir_band
    ).astype(np.float32)

    denominator = nir + red

    ndvi = np.divide(
        nir - red,
        denominator,
        out=np.zeros_like(nir),
        where=denominator != 0
    )

    return np.clip(
        ndvi,
        -1,
        1
    )