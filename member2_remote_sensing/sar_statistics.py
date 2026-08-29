import rasterio
import numpy as np

input_file = "data/input/test_sar.tif"

with rasterio.open(input_file) as src:
    sar = src.read(1).astype(np.float32)

print("SAR STATISTICS")
print("==============")

print("Shape:", sar.shape)
print("Min:", sar.min())
print("Max:", sar.max())
print("Mean:", sar.mean())
print("Std:", sar.std())
print("25th percentile:", np.percentile(sar, 25))
print("50th percentile:", np.percentile(sar, 50))
print("75th percentile:", np.percentile(sar, 75))