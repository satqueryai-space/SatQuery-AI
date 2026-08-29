import rasterio
import numpy as np
import matplotlib.pyplot as plt

from compare_ndvi import read_overlap

A_B04 = "data/real/image_A/B04.tiff"
A_B08 = "data/real/image_A/B08.tiff"

B_B04 = "data/real/image_B/B04.tiff"
B_B08 = "data/real/image_B/B08.tiff"


# Read aligned data
a_red, b_red, transform, crs = read_overlap(A_B04, B_B04)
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


# NDVI change
change = ndvi_b - ndvi_a


# Save GeoTIFF
output_tif = "data/output/ndvi_change.tif"

with rasterio.open(
    output_tif,
    "w",
    driver="GTiff",
    height=change.shape[0],
    width=change.shape[1],
    count=1,
    dtype="float32",
    crs=crs,
    transform=transform
) as dst:
    dst.write(change.astype(np.float32), 1)


# Create PNG
plt.figure(figsize=(10, 7))

plt.imshow(
    change,
    cmap="RdYlGn",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="NDVI Change (B - A)")
plt.title("NDVI Change Detection")

plt.tight_layout()

output_png = "data/output/ndvi_change_map.png"
plt.savefig(output_png, dpi=150)
plt.close()


# Statistics
loss = change < -0.2
gain = change > 0.2
stable = np.abs(change) <= 0.2

print("================================")
print("NDVI CHANGE DETECTION")
print("================================")

print("Shape:", change.shape)

print("Mean change:", change.mean())
print("Minimum:", change.min())
print("Maximum:", change.max())

print()
print("Vegetation LOSS:", loss.mean() * 100, "%")
print("Vegetation GAIN:", gain.mean() * 100, "%")
print("STABLE:", stable.mean() * 100, "%")

print()
print("Saved:", output_tif)
print("Saved:", output_png)

print()
print("CHANGE DETECTION COMPLETE")