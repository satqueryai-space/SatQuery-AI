import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np


# ==========================================
# INPUT FILES
# ==========================================

image_a = "data/real/image_A/B04.tiff"
image_b = "data/real/image_B/B04.tiff"

output_file = "data/output/image_B_aligned.tif"


# ==========================================
# OPEN IMAGE A
# ==========================================

with rasterio.open(image_a) as src_a:

    profile = src_a.profile.copy()

    target_crs = src_a.crs
    target_transform = src_a.transform
    target_width = src_a.width
    target_height = src_a.height

    print("IMAGE A")
    print("Shape:", (src_a.height, src_a.width))
    print("CRS:", src_a.crs)


# ==========================================
# OPEN IMAGE B
# ==========================================

with rasterio.open(image_b) as src_b:

    print()
    print("IMAGE B ORIGINAL")
    print("Shape:", (src_b.height, src_b.width))
    print("CRS:", src_b.crs)

    # Create empty array with Image A's shape
    aligned_b = np.zeros(
        (target_height, target_width),
        dtype=np.float32
    )

    # ======================================
    # REPROJECT / ALIGN IMAGE B
    # ======================================

    reproject(
        source=rasterio.band(src_b, 1),
        destination=aligned_b,
        src_transform=src_b.transform,
        src_crs=src_b.crs,
        dst_transform=target_transform,
        dst_crs=target_crs,
        resampling=Resampling.bilinear
    )


# ==========================================
# UPDATE OUTPUT PROFILE
# ==========================================

profile.update(
    driver="GTiff",
    height=target_height,
    width=target_width,
    count=1,
    dtype="float32",
    crs=target_crs,
    transform=target_transform,
    nodata=0
)


# ==========================================
# SAVE ALIGNED IMAGE
# ==========================================

with rasterio.open(output_file, "w", **profile) as dst:

    dst.write(aligned_b, 1)


# ==========================================
# VERIFY RESULT
# ==========================================

print()
print("IMAGE B ALIGNED")
print("================")

print("Original B shape:", (src_b.height, src_b.width))
print("Aligned B shape:", aligned_b.shape)

print("Target CRS:", target_crs)
print("Target resolution:", (profile["transform"].a,
                           abs(profile["transform"].e)))

print()
print("Saved:", output_file)
print()
print("IMAGE ALIGNMENT COMPLETE")