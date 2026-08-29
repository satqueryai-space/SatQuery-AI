import os


SUPPORTED_FORMATS = [".tif", ".tiff"]


def validate_file(path):
    """
    Check whether the file exists
    and has a supported format.
    """

    if not os.path.exists(path):
        return False, "File does not exist"

    extension = os.path.splitext(path)[1].lower()

    if extension not in SUPPORTED_FORMATS:
        return False, "Unsupported file format"

    return True, "Valid GeoTIFF/TIFF file"


def validate_image(image):
    """
    Check whether the loaded raster image is valid.

    Expected shape:
        (bands, height, width)
    """

    if image is None:
        return False, "Image is empty"

    if image.size == 0:
        return False, "Image contains no data"

    if len(image.shape) != 3:
        return False, "Expected shape: (bands, height, width)"

    bands, height, width = image.shape

    if bands == 0:
        return False, "Image has no bands"

    if height == 0 or width == 0:
        return False, "Image has invalid dimensions"

    return True, "Image is valid"