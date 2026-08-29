import rasterio


files = [
    "data/output/sar_change_clean.tif",
    "data/output/optical_change_clean.tif"
]


print("FUSION DATA CHECK")
print("=================")

for file in files:

    print()
    print("File:", file)

    with rasterio.open(file) as src:

        print("Shape:", (src.height, src.width))
        print("CRS:", src.crs)
        print("Bounds:", src.bounds)
        print("Resolution:", src.res)
        print("Transform:")
        print(src.transform)

print()
print("FUSION DATA CHECK COMPLETE")