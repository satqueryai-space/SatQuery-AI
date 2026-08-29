from preprocessing.geotiff import read_geotiff
from preprocessing.indices import calculate_ndvi
from preprocessing.masks import (
    create_vegetation_mask,
    vegetation_percentage
)
from utils.mask_utils import save_mask


IMAGE_PATH = "data/input/test_satellite.tif"
OUTPUT_PATH = "data/output/vegetation_mask.png"


# Read satellite image
image, metadata = read_geotiff(
    IMAGE_PATH
)


# Calculate NDVI
# Test image:
# Band 1 = Red
# Band 3 = NIR

ndvi = calculate_ndvi(
    image,
    red_band=1,
    nir_band=3
)


# Create vegetation mask
mask = create_vegetation_mask(
    ndvi,
    threshold=0.3
)


# Calculate vegetation percentage
percentage = vegetation_percentage(
    mask
)


print("\n==============================")
print(" VEGETATION ANALYSIS")
print("==============================")

print(
    f"NDVI shape: {ndvi.shape}"
)

print(
    f"Vegetation percentage: "
    f"{percentage:.2f}%"
)


# Save mask
save_mask(
    mask,
    OUTPUT_PATH
)


print("==============================")
print(" VEGETATION MASK COMPLETE")
print("==============================")