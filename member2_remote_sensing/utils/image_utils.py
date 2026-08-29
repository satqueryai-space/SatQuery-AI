import numpy as np
from PIL import Image


def save_rgb(rgb, output_path):
    """
    Save normalized RGB image as PNG.
    """

    rgb = np.clip(rgb * 255, 0, 255)

    rgb = rgb.astype(np.uint8)

    image = Image.fromarray(rgb)

    image.save(output_path)

    print(f"Saved image: {output_path}")