import rasterio
import numpy as np

red_file = "data/real/image_B/B04.tiff"
nir_file = "data/real/image_B/B08.tiff"
output_file = "data/output/real_ndvi_B.tif"

with rasterio.open(red_file) as red_src:
    red = red_src.read(1).astype(np.float32)
    profile = red_src.profile.copy()

with rasterio.open(nir_file) as nir_src:
    nir = nir_src.read(1).astype(np.float32)

denominator = nir + red

ndvi = np.divide(
    nir - red,
    denominator,
    out=np.zeros_like(nir),
    where=denominator != 0
)

ndvi = np.clip(ndvi, -1, 1)

profile.update(
    dtype="float32",
    count=1,
    nodata=-9999
)

ndvi_output = np.where(
    denominator != 0,
    ndvi,
    -9999
).astype(np.float32)

with rasterio.open(output_file, "w", **profile) as dst:
    dst.write(ndvi_output, 1)

print("IMAGE B NDVI SAVED")
print("==================")
print("Output:", output_file)
print("Shape:", ndvi.shape)
print("Min:", ndvi.min())
print("Max:", ndvi.max())
print("Mean:", ndvi.mean())