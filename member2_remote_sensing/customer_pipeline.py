import os
from pathlib import Path

import rasterio
import numpy as np
from rasterio.enums import Resampling


# ============================================================
# DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "data" / "input"
OUTPUT_DIR = BASE_DIR / "data" / "output"

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# VALIDATE TIFF
# ============================================================

def validate_tiff(file_path):

    try:
        with rasterio.open(file_path) as src:

            if src.width <= 0 or src.height <= 0:
                return False, "Image has invalid dimensions."

            if src.count <= 0:
                return False, "Image contains no bands."

            return True, "Valid GeoTIFF"

    except Exception as e:
        return False, str(e)


# ============================================================
# IMAGE INFORMATION
# ============================================================

def get_image_info(file_path):

    with rasterio.open(file_path) as src:

        return {
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "crs": str(src.crs),
            "dtype": str(src.dtypes[0]),
            "descriptions": list(src.descriptions),
            "transform": str(src.transform)
        }


# ============================================================
# PREPARE CUSTOMER IMAGES
# ============================================================

def prepare_customer_images(earlier_file, later_file):

    earlier_path = INPUT_DIR / "customer_optical_A.tif"
    later_path = INPUT_DIR / "customer_optical_B.tif"

    # Streamlit UploadedFile
    if hasattr(earlier_file, "getbuffer"):
        earlier_data = earlier_file.getbuffer()
    else:
        earlier_data = earlier_file

    if hasattr(later_file, "getbuffer"):
        later_data = later_file.getbuffer()
    else:
        later_data = later_file

    with open(earlier_path, "wb") as f:
        f.write(earlier_data)

    with open(later_path, "wb") as f:
        f.write(later_data)

    return str(earlier_path), str(later_path)


# ============================================================
# FIND RED + NIR BANDS
# ============================================================

def find_red_nir_bands(file_path):

    with rasterio.open(file_path) as src:

        count = src.count
        descriptions = src.descriptions

        red_band = None
        nir_band = None

        # ----------------------------------------------------
        # Try band descriptions first
        # ----------------------------------------------------

        for i, desc in enumerate(descriptions, start=1):

            if not desc:
                continue

            name = desc.lower()

            if "b04" in name or "red" in name:
                red_band = i

            if "b08" in name or "nir" in name:
                nir_band = i

        if red_band and nir_band:
            return red_band, nir_band

        # ----------------------------------------------------
        # Sentinel-2 style
        # B04 = Red
        # B08 = NIR
        # ----------------------------------------------------

        if count >= 8:
            return 4, 8

        # ----------------------------------------------------
        # Common 4-band RGB + NIR
        # Band 1 = Red
        # Band 4 = NIR
        # ----------------------------------------------------

        if count == 4:
            return 1, 4

        raise ValueError(
            f"Could not automatically determine Red/NIR bands. "
            f"Image contains {count} bands."
        )


# ============================================================
# CALCULATE NDVI
# ============================================================

def calculate_ndvi(file_path, output_file):

    red_band, nir_band = find_red_nir_bands(file_path)

    with rasterio.open(file_path) as src:

        red = src.read(red_band).astype(np.float32)
        nir = src.read(nir_band).astype(np.float32)

        profile = src.profile.copy()

    if red.shape != nir.shape:

        raise ValueError(
            f"Red and NIR dimensions do not match: "
            f"{red.shape} vs {nir.shape}"
        )

    # --------------------------------------------------------
    # NDVI = (NIR - RED) / (NIR + RED)
    # --------------------------------------------------------

    denominator = nir + red

    ndvi = np.divide(
        nir - red,
        denominator,
        out=np.zeros_like(nir, dtype=np.float32),
        where=denominator != 0
    )

    ndvi = np.clip(ndvi, -1, 1)

    # --------------------------------------------------------
    # Invalid pixels
    # --------------------------------------------------------

    ndvi_output = np.where(
        denominator != 0,
        ndvi,
        -9999
    ).astype(np.float32)

    # --------------------------------------------------------
    # Save GeoTIFF
    # --------------------------------------------------------

    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=-9999
    )

    with rasterio.open(output_file, "w", **profile) as dst:
        dst.write(ndvi_output, 1)

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    valid = ndvi[denominator != 0]

    if valid.size > 0:
        minimum = float(valid.min())
        maximum = float(valid.max())
        mean = float(valid.mean())
    else:
        minimum = 0.0
        maximum = 0.0
        mean = 0.0

    return {
        "output": str(output_file),
        "red_band": red_band,
        "nir_band": nir_band,
        "min": minimum,
        "max": maximum,
        "mean": mean
    }


# ============================================================
# NDVI CHANGE
# ============================================================

def calculate_ndvi_change(earlier_ndvi, later_ndvi, output_file):

    # --------------------------------------------------------
    # Read earlier NDVI
    # --------------------------------------------------------

    with rasterio.open(earlier_ndvi) as src_a:

        ndvi_a = src_a.read(1).astype(np.float32)

        profile = src_a.profile.copy()

        target_height = src_a.height
        target_width = src_a.width

    # --------------------------------------------------------
    # Read later NDVI
    # --------------------------------------------------------

    with rasterio.open(later_ndvi) as src_b:

        if (
            src_b.height != target_height
            or src_b.width != target_width
        ):

            print(
                "Different dimensions detected."
            )

            print(
                f"Earlier: {target_width} x {target_height}"
            )

            print(
                f"Later: {src_b.width} x {src_b.height}"
            )

            print(
                "Resizing later NDVI to earlier image dimensions..."
            )

            ndvi_b = src_b.read(
                1,
                out_shape=(
                    target_height,
                    target_width
                ),
                resampling=Resampling.bilinear
            ).astype(np.float32)

        else:

            ndvi_b = src_b.read(1).astype(np.float32)

    # --------------------------------------------------------
    # Calculate NDVI change
    # --------------------------------------------------------

    change = ndvi_b - ndvi_a

    # --------------------------------------------------------
    # Remove invalid numerical values
    # --------------------------------------------------------

    change = np.nan_to_num(
        change,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # --------------------------------------------------------
    # Save change map
    # --------------------------------------------------------

    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        height=target_height,
        width=target_width,
        nodata=-9999
    )

    change_output = np.where(
        np.isfinite(change),
        change,
        -9999
    ).astype(np.float32)

    with rasterio.open(output_file, "w", **profile) as dst:
        dst.write(change_output, 1)

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    valid = change_output[change_output != -9999]

    return {
        "output": str(output_file),
        "min": float(valid.min()) if valid.size else 0.0,
        "max": float(valid.max()) if valid.size else 0.0,
        "mean": float(valid.mean()) if valid.size else 0.0
    }


# ============================================================
# MAIN CUSTOMER PIPELINE
# ============================================================

def run_pipeline(earlier_file, later_file):

    print()
    print("=" * 60)
    print("                 SATQUERY-AI")
    print("           CUSTOMER REMOTE SENSING")
    print("=" * 60)

    # ========================================================
    # 1. SAVE CUSTOMER FILES
    # ========================================================

    print("\n[1/5] Preparing customer images...")

    optical_a, optical_b = prepare_customer_images(
        earlier_file,
        later_file
    )

    print("Earlier:", optical_a)
    print("Later:", optical_b)

    # ========================================================
    # 2. VALIDATE
    # ========================================================

    print("\n[2/5] Validating GeoTIFF files...")

    valid_a, message_a = validate_tiff(optical_a)
    valid_b, message_b = validate_tiff(optical_b)

    if not valid_a:

        raise ValueError(
            "Earlier image is invalid: " + message_a
        )

    if not valid_b:

        raise ValueError(
            "Later image is invalid: " + message_b
        )

    print("Earlier:", message_a)
    print("Later:", message_b)

    # ========================================================
    # 3. IMAGE INFORMATION
    # ========================================================

    print("\n[3/5] Inspecting satellite images...")

    earlier_info = get_image_info(optical_a)
    later_info = get_image_info(optical_b)

    print(
        "Earlier:",
        earlier_info["width"],
        "x",
        earlier_info["height"],
        "| Bands:",
        earlier_info["bands"]
    )

    print(
        "Later:",
        later_info["width"],
        "x",
        later_info["height"],
        "| Bands:",
        later_info["bands"]
    )

    # ========================================================
    # 4. NDVI ANALYSIS
    # ========================================================

    print("\n[4/5] Calculating NDVI...")

    earlier_ndvi = OUTPUT_DIR / "customer_ndvi_A.tif"
    later_ndvi = OUTPUT_DIR / "customer_ndvi_B.tif"

    ndvi_a = calculate_ndvi(
        optical_a,
        earlier_ndvi
    )

    ndvi_b = calculate_ndvi(
        optical_b,
        later_ndvi
    )

    print("Earlier NDVI:", earlier_ndvi)
    print("Later NDVI:", later_ndvi)

    print(
        "Earlier NDVI mean:",
        ndvi_a["mean"]
    )

    print(
        "Later NDVI mean:",
        ndvi_b["mean"]
    )

    # ========================================================
    # 5. NDVI CHANGE
    # ========================================================

    print("\n[5/5] Calculating vegetation change...")

    change_file = OUTPUT_DIR / "customer_ndvi_change.tif"

    change = calculate_ndvi_change(
        earlier_ndvi,
        later_ndvi,
        change_file
    )

    print("NDVI change:", change_file)

    print("Change minimum:", change["min"])
    print("Change maximum:", change["max"])
    print("Change mean:", change["mean"])

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print()
    print("=" * 60)
    print("             CUSTOMER ANALYSIS COMPLETE")
    print("=" * 60)

    return {

        "status": "completed",

        "earlier_image": optical_a,
        "later_image": optical_b,

        "earlier_info": earlier_info,
        "later_info": later_info,

        "earlier_ndvi": ndvi_a,
        "later_ndvi": ndvi_b,

        "ndvi_change": change,

        "outputs": {
            "earlier_ndvi": str(earlier_ndvi),
            "later_ndvi": str(later_ndvi),
            "ndvi_change": str(change_file)
        }
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    earlier_file = INPUT_DIR / "customer_optical_A.tif"
    later_file = INPUT_DIR / "customer_optical_B.tif"

    print("Testing customer pipeline...")

    if not earlier_file.exists():

        print(
            "ERROR: customer_optical_A.tif not found"
        )
        exit()

    if not later_file.exists():

        print(
            "ERROR: customer_optical_B.tif not found"
        )
        exit()

    try:

        # Read existing TIFF files as bytes
        earlier_data = earlier_file.read_bytes()
        later_data = later_file.read_bytes()

        result = run_pipeline(
            earlier_data,
            later_data
        )

        print()
        print("=" * 60)
        print("PIPELINE TEST SUCCESSFUL")
        print("=" * 60)

        print("\nOutputs:")

        for name, path in result["outputs"].items():

            print(
                f"{name}: {path}"
            )

    except Exception as e:

        print()
        print("=" * 60)
        print("PIPELINE TEST FAILED")
        print("=" * 60)

        print("Error:", str(e))