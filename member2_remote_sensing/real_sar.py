import rasterio
import numpy as np
from PIL import Image

from preprocessing.sar import normalize_sar, sar_to_uint8

input_file = "data/input/test_sar.tif"
output_file = "data/output/sar_preview.png"

with rasterio.open(input_file) as src:
    sar = src.read()

normalized = normalize_sar(sar)

preview = sar_to_uint8(normalized)

# Use first band for grayscale preview
Image.fromarray(preview[0]).save(output_file)

print("SAR PREVIEW SAVED")
print("=================")
print("Shape:", sar.shape)
print("Min:", sar.min())
print("Max:", sar.max())
print("Mean:", sar.mean())
print("Saved:", output_file)