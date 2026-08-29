import rasterio
import numpy as np
from rasterio.transform import from_origin


width = 512
height = 512

# Simulated single-band SAR data
sar = np.random.randint(
    0,
    10000,
    (height, width),
    dtype=np.uint16
)


output_path = "data/input/test_sar.tif"


transform = from_origin(
    77.0,
    13.0,
    0.0001,
    0.0001
)


with rasterio.open(
    output_path,
    "w",
    driver="GTiff",
    height=height,
    width=width,
    count=1,
    dtype=sar.dtype,
    crs="EPSG:4326",
    transform=transform
) as dst:

    dst.write(sar, 1)


print("Test SAR GeoTIFF created successfully!")
print(output_path)