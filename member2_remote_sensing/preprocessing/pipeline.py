from preprocessing.geotiff import read_geotiff
from preprocessing.validator import validate_image
from preprocessing.optical import normalize_optical
from preprocessing.sar import normalize_sar
from preprocessing.model_input import prepare_model_input


def process_image(
    file_path,
    sensor,
    prepare_for_model=False,
    size=512
):

    # Read GeoTIFF
    image, metadata = read_geotiff(
        file_path
    )

    # Validate
    valid, message = validate_image(
        image
    )

    if not valid:
        raise ValueError(message)

    sensor = sensor.upper()

    # Sensor-specific preprocessing
    if sensor == "OPTICAL":

        processed = normalize_optical(
            image
        )

    elif sensor == "SAR":

        processed = normalize_sar(
            image
        )

    else:

        raise ValueError(
            "Sensor must be OPTICAL or SAR"
        )

    # Optional model preparation
    if prepare_for_model:

        processed = prepare_model_input(
            processed,
            size
        )

    return {
        "image": processed,
        "metadata": metadata,
        "sensor": sensor
    }