import rasterio
import numpy as np
from PIL import Image

sar_a_file = "data/input/test_sar.tif"
sar_b_file = "data/input/test_sar_B.tif"

output_file = "data/output/sar_change_binary.png"

with rasterio.open(sar_a_file) as src:
    sar_a = src.read(1).astype(np.float32)

with rasterio.open(sar_b_file) as src:
    sar_b = src.read(1).astype(np.float32)

# Calculate difference
difference = np.abs(sar_b - sar_a)

# Threshold
threshold = 200

change = difference >= threshold

# Convert to black/white
change_map = (change * 255).astype(np.uint8)

Image.fromarray(change_map).save(output_file)

print("SAR CHANGE MAP")
print("==============")
print("Shape:", change_map.shape)
print("Threshold:", threshold)
print("Changed pixels:", change.sum())
print("Changed percentage:", change.mean() * 100)
print("Saved:", output_file)