import cv2
import numpy as np


def resize_image(image, size=512):
    """
    Resize a processed image.

    Input:
        (bands, height, width)

    Output:
        (bands, size, size)
    """

    resized = []

    for band in image:

        band_resized = cv2.resize(
            band,
            (size, size),
            interpolation=cv2.INTER_LINEAR
        )

        resized.append(band_resized)

    return np.array(resized, dtype=np.float32)


def convert_to_hwc(image):
    """
    Convert:
        (bands, height, width)

    to:
        (height, width, bands)
    """

    return np.transpose(
        image,
        (1, 2, 0)
    )


def prepare_model_input(image, size=512):
    """
    Prepare processed satellite image
    for model/VLM input.
    """

    image = resize_image(
        image,
        size
    )

    image = convert_to_hwc(
        image
    )

    return image