import rasterio


def inspect_dataset(file_path):

    print("\n================================")
    print(" SATELLITE DATASET INSPECTOR")
    print("================================")

    with rasterio.open(file_path) as src:

        print("\nFile:")
        print(file_path)

        print("\nDimensions:")
        print("Width :", src.width)
        print("Height:", src.height)

        print("\nNumber of bands:")
        print(src.count)

        print("\nData type:")
        print(src.dtypes)

        print("\nCRS:")
        print(src.crs)

        print("\nResolution:")
        print(src.res)

        print("\nBounds:")
        print(src.bounds)

        print("\nNoData value:")
        print(src.nodata)

        print("\nBand descriptions:")

        for i in range(1, src.count + 1):

            description = src.descriptions[i - 1]

            print(
                f"Band {i}: {description}"
            )

        print("\nBand statistics:")

        for i in range(1, src.count + 1):

            band = src.read(i)

            print(
                f"Band {i}: "
                f"min={band.min()} "
                f"max={band.max()} "
                f"mean={band.mean():.2f}"
            )

    print("\n================================")
    print(" INSPECTION COMPLETE")
    print("================================")