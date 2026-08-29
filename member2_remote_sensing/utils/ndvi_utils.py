import matplotlib.pyplot as plt


def save_ndvi(ndvi, output_path):

    plt.figure(figsize=(6, 6))

    plt.imshow(
        ndvi,
        cmap="RdYlGn",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="NDVI")

    plt.axis("off")

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved NDVI map: {output_path}")