import rasterio
import numpy as np
from rasterio.transform import from_origin


# Image size
width = 512
height = 512

# Create 3 bands
red = np.random.randint(0, 10000, (height, width), dtype=np.uint16)
green = np.random.randint(0, 10000, (height, width), dtype=np.uint16)
blue = np.random.randint(0, 10000, (height, width), dtype=np.uint16)

image = np.array([red, green, blue])


# Output file
output_path = "data/input/test_satellite.tif"


# Basic GeoTIFF metadata
transform = from_origin(
    77.0,       # longitude
    13.0,       # latitude
    0.0001,     # pixel width
    0.0001      # pixel height
)


with rasterio.open(
    output_path,
    "w",
    driver="GTiff",
    height=height,
    width=width,
    count=3,
    dtype=image.dtype,
    crs="EPSG:4326",
    transform=transform
) as dst:

    dst.write(image)


print("Test GeoTIFF created successfully!")
print(output_path)