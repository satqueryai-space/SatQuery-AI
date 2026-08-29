import rasterio
import numpy as np

image_a = "data/real/image_A/B04.tiff"
image_b = "data/output/image_B_aligned.tif"

with rasterio.open(image_a) as src:
    a = src.read(1).astype(np.float32)

with rasterio.open(image_b) as src:
    b = src.read(1).astype(np.float32)

# Absolute difference
difference = np.abs(b - a)

print("OPTICAL THRESHOLD TEST")
print("======================")
print("Shape:", difference.shape)
print("Minimum difference:", difference.min())
print("Maximum difference:", difference.max())
print("Mean difference:", difference.mean())
print()

thresholds = [
    1000,
    2000,
    3000,
    4000,
    5000,
    6000,
    8000,
    10000,
    12000,
    15000,
    20000
]

for threshold in thresholds:

    change = difference >= threshold

    changed_pixels = change.sum()
    percentage = change.mean() * 100

    print(
        f"Threshold: {threshold:5d} | "
        f"Changed: {changed_pixels:6d} | "
        f"Percentage: {percentage:.2f}%"
    )