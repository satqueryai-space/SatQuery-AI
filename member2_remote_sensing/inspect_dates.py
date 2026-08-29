import rasterio
import glob
import os


files = glob.glob("data/real/image_A/*.tiff")
files += glob.glob("data/real/image_B/*.tiff")


print("SATELLITE IMAGE INFORMATION")
print("============================")


for file in files:

    print()
    print("FILE:", os.path.basename(file))

    with rasterio.open(file) as src:

        print("Shape:", (src.height, src.width))
        print("CRS:", src.crs)
        print("Bounds:", src.bounds)
        print("Resolution:", src.res)

        print("Metadata:")
        for key, value in src.tags().items():
            print(" ", key, "=", value)


print()
print("DONE")