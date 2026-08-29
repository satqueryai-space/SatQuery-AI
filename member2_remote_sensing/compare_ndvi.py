import rasterio
import numpy as np
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds

A_B04 = "data/real/image_A/B04.tiff"
A_B08 = "data/real/image_A/B08.tiff"

B_B04 = "data/real/image_B/B04.tiff"
B_B08 = "data/real/image_B/B08.tiff"


def read_overlap(a_file, b_file):
    with rasterio.open(a_file) as a, rasterio.open(b_file) as b:

        # Find common geographic area
        left = max(a.bounds.left, b.bounds.left)
        right = min(a.bounds.right, b.bounds.right)
        bottom = max(a.bounds.bottom, b.bounds.bottom)
        top = min(a.bounds.top, b.bounds.top)

        # Grid of Image A for the common area
        window = from_bounds(
            left, bottom, right, top,
            transform=a.transform
        )

        window = window.round_offsets().round_lengths()

        a_data = a.read(1, window=window).astype(np.float32)
        a_transform = a.window_transform(window)

        # Create Image B on Image A's grid
        b_data = np.zeros_like(a_data, dtype=np.float32)

        reproject(
            source=rasterio.band(b, 1),
            destination=b_data,
            src_transform=b.transform,
            src_crs=b.crs,
            dst_transform=a_transform,
            dst_crs=a.crs,
            resampling=Resampling.bilinear
        )

        return a_data, b_data, a_transform, a.crs


# B04
a_red, b_red, transform, crs = read_overlap(A_B04, B_B04)

# B08
a_nir, b_nir, _, _ = read_overlap(A_B08, B_B08)


# NDVI
a_den = a_nir + a_red
b_den = b_nir + b_red

ndvi_a = np.divide(
    a_nir - a_red,
    a_den,
    out=np.zeros_like(a_nir),
    where=a_den != 0
)

ndvi_b = np.divide(
    b_nir - b_red,
    b_den,
    out=np.zeros_like(b_nir),
    where=b_den != 0
)

ndvi_a = np.clip(ndvi_a, -1, 1)
ndvi_b = np.clip(ndvi_b, -1, 1)


# Difference
difference = ndvi_b - ndvi_a


print("================================")
print("NDVI CHANGE ANALYSIS")
print("================================")

print("Common shape:", ndvi_a.shape)

print("\nIMAGE A NDVI")
print("Min:", ndvi_a.min())
print("Max:", ndvi_a.max())
print("Mean:", ndvi_a.mean())

print("\nIMAGE B NDVI")
print("Min:", ndvi_b.min())
print("Max:", ndvi_b.max())
print("Mean:", ndvi_b.mean())

print("\nNDVI DIFFERENCE (B - A)")
print("Min:", difference.min())
print("Max:", difference.max())
print("Mean:", difference.mean())

print("\nAbsolute difference:")
print("Mean:", np.mean(np.abs(difference)))
print("Max:", np.max(np.abs(difference)))

print("\nDONE")