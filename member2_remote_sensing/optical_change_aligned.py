import rasterio
import numpy as np
from PIL import Image
from scipy import ndimage


# ==============================
# INPUT / OUTPUT
# ==============================

image_a_file = "data/real/image_A/B04.tiff"
image_b_file = "data/output/image_B_aligned.tif"

output_png = "data/output/optical_change_clean.png"
output_tif = "data/output/optical_change_clean.tif"


# ==============================
# READ IMAGE A
# ==============================

with rasterio.open(image_a_file) as src:
    image_a = src.read(1).astype(np.float32)
    profile = src.profile


# ==============================
# READ ALIGNED IMAGE B
# ==============================

with rasterio.open(image_b_file) as src:
    image_b = src.read(1).astype(np.float32)


print("OPTICAL CHANGE DETECTION")
print("========================")

print("Image A shape:", image_a.shape)
print("Image B shape:", image_b.shape)


# ==============================
# CHECK SHAPE
# ==============================

if image_a.shape != image_b.shape:
    raise ValueError(
        f"Shape mismatch: {image_a.shape} vs {image_b.shape}"
    )


print("Common shape:", image_a.shape)


# ==============================
# CALCULATE DIFFERENCE
# ==============================

difference = np.abs(image_b - image_a)


print()
print("Difference statistics:")
print("Minimum:", difference.min())
print("Maximum:", difference.max())
print("Mean:", difference.mean())


# ==============================
# THRESHOLD
# ==============================

threshold = 20000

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
# CONVERT TO BLACK / WHITE
# ==============================

change_map = (clean_change * 255).astype(np.uint8)


# ==============================
# SAVE PNG
# ==============================

Image.fromarray(change_map).save(output_png)


# ==============================
# SAVE GEOTIFF
# ==============================

profile.update(
    dtype=rasterio.uint8,
    count=1,
    height=change_map.shape[0],
    width=change_map.shape[1]
)

with rasterio.open(output_tif, "w", **profile) as dst:

    dst.write(change_map, 1)


# ==============================
# RESULTS
# ==============================

print()
print("OPTICAL CLEAN CHANGE MAP")
print("=========================")

print("Shape:", clean_change.shape)
print("Threshold:", threshold)
print("Minimum region size:", min_size)

print("Changed pixels:", clean_change.sum())

print(
    "Change percentage:",
    clean_change.mean() * 100,
    "%"
)

print()
print("Saved PNG:", output_png)
print("Saved GeoTIFF:", output_tif)

print()
print("OPTICAL CHANGE DETECTION COMPLETE")