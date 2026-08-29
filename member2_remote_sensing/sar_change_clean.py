import rasterio
import numpy as np
from PIL import Image
from scipy import ndimage

# ==============================
# INPUT / OUTPUT FILES
# ==============================

sar_a_file = "data/input/test_sar.tif"
sar_b_file = "data/input/test_sar_B.tif"

output_png = "data/output/sar_change_clean.png"
output_tif = "data/output/sar_change_clean.tif"


# ==============================
# READ SAR IMAGE A
# ==============================

with rasterio.open(sar_a_file) as src:
    sar_a = src.read(1).astype(np.float32)

    # Save geographic information
    profile = src.profile.copy()


# ==============================
# READ SAR IMAGE B
# ==============================

with rasterio.open(sar_b_file) as src:
    sar_b = src.read(1).astype(np.float32)


# ==============================
# CHECK IMAGE SIZE
# ==============================

if sar_a.shape != sar_b.shape:
    raise ValueError(
        f"SAR images have different shapes: "
        f"A={sar_a.shape}, B={sar_b.shape}"
    )


# ==============================
# CALCULATE CHANGE
# ==============================

difference = np.abs(sar_b - sar_a)


# ==============================
# THRESHOLD
# ==============================

threshold = 3000

change = difference >= threshold


# ==============================
# REMOVE SMALL NOISY REGIONS
# ==============================

labeled, num_features = ndimage.label(change)

sizes = np.bincount(labeled.ravel())

min_size = 20

clean_change = np.zeros_like(change, dtype=bool)

for i in range(1, num_features + 1):

    if sizes[i] >= min_size:
        clean_change[labeled == i] = True


# ==============================
# CREATE PNG
# ==============================

change_map = (clean_change * 255).astype(np.uint8)

Image.fromarray(change_map).save(output_png)


# ==============================
# CREATE GEOREFERENCED GEOTIFF
# ==============================

profile.update(
    driver="GTiff",
    dtype=rasterio.uint8,
    count=1,
    nodata=0,
    compress="lzw"
)

with rasterio.open(output_tif, "w", **profile) as dst:
    dst.write(clean_change.astype(np.uint8), 1)


# ==============================
# RESULTS
# ==============================

print()
print("SAR CLEAN CHANGE MAP")
print("====================")
print("Shape:", clean_change.shape)
print("Threshold:", threshold)
print("Minimum region size:", min_size)
print("Changed pixels:", clean_change.sum())
print("Changed percentage:", clean_change.mean() * 100)

print()
print("Saved PNG:", output_png)
print("Saved GeoTIFF:", output_tif)

print()
print("SAR CHANGE DETECTION COMPLETE")