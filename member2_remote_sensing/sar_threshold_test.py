import rasterio
import numpy as np

sar_a_file = "data/input/test_sar.tif"
sar_b_file = "data/input/test_sar_B.tif"

with rasterio.open(sar_a_file) as src:
    sar_a = src.read(1).astype(np.float32)

with rasterio.open(sar_b_file) as src:
    sar_b = src.read(1).astype(np.float32)

difference = np.abs(sar_b - sar_a)

print("SAR THRESHOLD TEST")
print("==================")

for threshold in [200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000]:
    change = difference >= threshold

    print(
        "Threshold:", threshold,
        "| Changed:", change.sum(),
        "| Percentage:", round(change.mean() * 100, 2), "%"
    )