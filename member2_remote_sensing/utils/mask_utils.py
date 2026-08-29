import matplotlib.pyplot as plt


def save_mask(mask, output_path):

    plt.figure(figsize=(6, 6))

    plt.imshow(mask)

    plt.title("Vegetation Mask")

    plt.axis("off")

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved vegetation mask: {output_path}"
    )