import rasterio
import numpy as np
from PIL import Image

ndvi_file = "data/output/real_ndvi.tif"
output_file = "data/output/real_vegetation_mask.png"

with rasterio.open(ndvi_file) as src:
    ndvi = src.read(1)

# Vegetation threshold
vegetation = ndvi > 0.30

percentage = vegetation.mean() * 100

mask = (vegetation * 255).astype(np.uint8)

Image.fromarray(mask).save(output_file)

print("REAL VEGETATION MASK")
print("====================")
print("NDVI shape:", ndvi.shape)
print("Threshold: 0.30")
print(f"Vegetation percentage: {percentage:.2f}%")
print("Saved:", output_file)