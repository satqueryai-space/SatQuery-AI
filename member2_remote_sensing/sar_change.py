import rasterio
import numpy as np
from PIL import Image

sar_a_file = "data/input/test_sar.tif"
sar_b_file = "data/input/test_sar_B.tif"

output_file = "data/output/sar_change_map.png"

# Read SAR A
with rasterio.open(sar_a_file) as src:
    sar_a = src.read(1).astype(np.float32)

# Read SAR B
with rasterio.open(sar_b_file) as src:
    sar_b = src.read(1).astype(np.float32)

# Calculate absolute difference
difference = np.abs(sar_b - sar_a)

# Normalize difference to 0-255
difference = difference / difference.max() * 255

difference = difference.astype(np.uint8)

# Save change map
Image.fromarray(difference).save(output_file)

print("SAR CHANGE DETECTION")
print("====================")
print("Shape:", difference.shape)
print("Minimum change:", difference.min())
print("Maximum change:", difference.max())
print("Mean change:", difference.mean())
print("Saved:", output_file)