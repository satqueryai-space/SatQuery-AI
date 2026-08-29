import rasterio


# ==============================
# INPUT FILE
# ==============================

input_file = "data/output/sar_change_clean.tif"


# ==============================
# OPEN GEOTIFF
# ==============================

with rasterio.open(input_file) as src:

    print()
    print("SAR GEOTIFF VERIFICATION")
    print("========================")

    print("File:", input_file)
    print("Shape:", (src.height, src.width))
    print("Bands:", src.count)
    print("Data type:", src.dtypes[0])

    print()
    print("CRS:", src.crs)

    print()
    print("Bounds:")
    print(src.bounds)

    print()
    print("Resolution:")
    print(src.res)

    print()
    print("Transform:")
    print(src.transform)

    print()
    print("NoData value:", src.nodata)

    print()
    print("Driver:", src.driver)

    print()
    print("GeoTIFF verification complete!")