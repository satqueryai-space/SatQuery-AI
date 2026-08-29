import rasterio
import numpy as np

B04 = "data/real/image_A/B04.tiff"
B08 = "data/real/image_A/B08.tiff"

with rasterio.open(B04) as red_src:
    red = red_src.read(1).astype(np.float32)

with rasterio.open(B08) as nir_src:
    nir = nir_src.read(1).astype(np.float32)

denominator = nir + red

ndvi = np.divide(
    nir - red,
    denominator,
    out=np.zeros_like(nir),
    where=denominator != 0
)

ndvi = np.clip(ndvi, -1, 1)

print("REAL SENTINEL-2 NDVI")
print("====================")
print("Shape:", ndvi.shape)
print("Min:", ndvi.min())
print("Max:", ndvi.max())
print("Mean:", ndvi.mean())