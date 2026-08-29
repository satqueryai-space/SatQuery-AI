import rasterio


def read_geotiff(file_path):

    with rasterio.open(file_path) as src:

        image = src.read()

        metadata = {
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "crs": str(src.crs),
            "dtype": str(src.dtypes[0]),
            "resolution": src.res,
            "bounds": str(src.bounds)
        }

    return image, metadata