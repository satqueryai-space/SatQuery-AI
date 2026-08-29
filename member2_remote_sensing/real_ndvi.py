import os
import rasterio
import numpy as np


def calculate_ndvi(red_file, nir_file, output_file):
    """
    Calculate NDVI from Red and NIR GeoTIFF bands.

    NDVI = (NIR - Red) / (NIR + Red)
    """

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with rasterio.open(red_file) as red_src:
        red = red_src.read(1).astype(np.float32)
        profile = red_src.profile.copy()

    with rasterio.open(nir_file) as nir_src:
        nir = nir_src.read(1).astype(np.float32)

    if red.shape != nir.shape:
        raise ValueError(
            f"Red and NIR images have different shapes: "
            f"{red.shape} vs {nir.shape}"
        )

    denominator = nir + red

    ndvi = np.divide(
        nir - red,
        denominator,
        out=np.zeros_like(nir, dtype=np.float32),
        where=denominator != 0
    )

    ndvi = np.clip(ndvi, -1, 1)

    ndvi_output = np.where(
        denominator != 0,
        ndvi,
        -9999
    ).astype(np.float32)

    profile.update(
        dtype="float32",
        count=1,
        nodata=-9999
    )

    with rasterio.open(output_file, "w", **profile) as dst:
        dst.write(ndvi_output, 1)

    valid_pixels = ndvi[denominator != 0]

    statistics = {
        "min": float(valid_pixels.min()) if valid_pixels.size else 0.0,
        "max": float(valid_pixels.max()) if valid_pixels.size else 0.0,
        "mean": float(valid_pixels.mean()) if valid_pixels.size else 0.0,
        "shape": list(ndvi.shape)
    }

    return {
        "output": output_file,
        "statistics": statistics
    }


# ============================================================
# TEST WITH EXISTING REAL DATA
# ============================================================

if __name__ == "__main__":

    red_file = "data/real/image_A/B04.tiff"
    nir_file = "data/real/image_A/B08.tiff"
    output_file = "data/output/real_ndvi.tif"

    result = calculate_ndvi(
        red_file,
        nir_file,
        output_file
    )

    print("REAL NDVI SAVED")
    print("================")
    print("Output:", result["output"])
    print("Shape:", result["statistics"]["shape"])
    print("Min:", result["statistics"]["min"])
    print("Max:", result["statistics"]["max"])
    print("Mean:", result["statistics"]["mean"])