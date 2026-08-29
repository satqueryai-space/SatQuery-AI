import rasterio
import numpy as np

input_file = "data/input/test_sar.tif"
output_file = "data/input/test_sar_B.tif"

with rasterio.open(input_file) as src:
    data = src.read().astype(np.float32)
    profile = src.profile.copy()

# Create an artificial change in the center
h, w = data.shape[1:]
y1, y2 = h // 3, 2 * h // 3
x1, x2 = w // 3, 2 * w // 3

data[0, y1:y2, x1:x2] *= 0.5

data = np.clip(data, 0, 9999)

profile.update(dtype="float32")

with rasterio.open(output_file, "w", **profile) as dst:
    dst.write(data)

print("SECOND SAR IMAGE CREATED")
print("=========================")
print("Shape:", data.shape)
print("Saved:", output_file)