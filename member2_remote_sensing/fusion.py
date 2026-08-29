import rasterio
import numpy as np
from PIL import Image


# ============================================================
# FILE PATHS
# ============================================================

optical_file = "data/output/optical_change_clean.tif"
sar_file = "data/output/sar_change_clean.tif"

output_png = "data/output/fused_change_map.png"
output_tif = "data/output/fused_change_map.tif"


# ============================================================
# LOAD OPTICAL
# ============================================================

print()
print("========================================")
print("MULTIMODAL OPTICAL + SAR FUSION")
print("========================================")

with rasterio.open(optical_file) as src:

    optical = src.read(1)

    profile = src.profile.copy()
    transform = src.transform
    crs = src.crs

print()
print("Optical shape:", optical.shape)
print("Optical CRS:", crs)


# ============================================================
# LOAD SAR
# ============================================================

with rasterio.open(sar_file) as src:

    sar = src.read(1)

print("SAR shape:", sar.shape)


# ============================================================
# CONVERT TO BINARY
# ============================================================

optical_change = optical > 0
sar_change = sar > 0


# ============================================================
# ALIGN SAR TO OPTICAL GRID
# ============================================================

height, width = optical_change.shape

sar_image = Image.fromarray(
    (sar_change * 255).astype(np.uint8)
)

sar_resized = sar_image.resize(
    (width, height),
    Image.Resampling.NEAREST
)

sar_change = np.array(sar_resized) > 0


# ============================================================
# CREATE 4-CLASS FUSION MAP
# ============================================================

# 0 = No change
# 1 = SAR-only change
# 2 = Optical-only change
# 3 = Optical + SAR change


fused = np.zeros(
    optical_change.shape,
    dtype=np.uint8
)


# SAR ONLY
fused[
    (~optical_change) & sar_change
] = 1


# OPTICAL ONLY
fused[
    optical_change & (~sar_change)
] = 2


# BOTH SENSORS
fused[
    optical_change & sar_change
] = 3


# ============================================================
# STATISTICS
# ============================================================

total_pixels = fused.size

no_change_pixels = np.sum(fused == 0)
sar_only_pixels = np.sum(fused == 1)
optical_only_pixels = np.sum(fused == 2)
both_pixels = np.sum(fused == 3)

sar_only_percentage = (
    sar_only_pixels / total_pixels
) * 100

optical_only_percentage = (
    optical_only_pixels / total_pixels
) * 100

both_percentage = (
    both_pixels / total_pixels
) * 100

total_change_pixels = (
    sar_only_pixels
    +
    optical_only_pixels
    +
    both_pixels
)

total_change_percentage = (
    total_change_pixels / total_pixels
) * 100


# ============================================================
# CREATE COLORED PNG
# ============================================================

rgb = np.zeros(
    (height, width, 3),
    dtype=np.uint8
)


# BLACK = NO CHANGE
rgb[fused == 0] = [0, 0, 0]


# BLUE = SAR ONLY
rgb[fused == 1] = [0, 100, 255]


# YELLOW = OPTICAL ONLY
rgb[fused == 2] = [255, 220, 0]


# RED = BOTH SENSORS
rgb[fused == 3] = [255, 0, 0]


Image.fromarray(rgb).save(output_png)


# ============================================================
# SAVE CLASS MAP AS GEOTIFF
# ============================================================

profile.update(
    dtype=rasterio.uint8,
    count=1,
    compress="lzw"
)

with rasterio.open(
    output_tif,
    "w",
    **profile
) as dst:

    dst.write(fused, 1)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("========================================")
print("FUSION RESULTS")
print("========================================")

print("Final shape:", fused.shape)

print()
print("NO CHANGE")
print("Pixels:", no_change_pixels)
print(
    "Percentage:",
    round(
        (no_change_pixels / total_pixels) * 100,
        2
    ),
    "%"
)

print()
print("SAR ONLY")
print("Pixels:", sar_only_pixels)
print(
    "Percentage:",
    round(sar_only_percentage, 2),
    "%"
)

print()
print("OPTICAL ONLY")
print("Pixels:", optical_only_pixels)
print(
    "Percentage:",
    round(optical_only_percentage, 2),
    "%"
)

print()
print("OPTICAL + SAR")
print("Pixels:", both_pixels)
print(
    "Percentage:",
    round(both_percentage, 2),
    "%"
)

print()
print("TOTAL CHANGE")
print("Pixels:", total_change_pixels)
print(
    "Percentage:",
    round(total_change_percentage, 2),
    "%"
)

print()
print("========================================")
print("FUSION LEGEND")
print("========================================")

print("BLACK  = No change")
print("BLUE   = SAR only")
print("YELLOW = Optical only")
print("RED    = Optical + SAR")
 
print()
print("Saved PNG:", output_png)
print("Saved GeoTIFF:", output_tif)

print()
print("========================================")
print("MULTIMODAL FUSION COMPLETE")
print("========================================")