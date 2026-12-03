import cv2
import numpy as np
import pandas as pd
import tifffile

from config import FOLDERS

def preprocess(image):
   
    image = image.astype(np.float32)

    # Convert image to 8-bit for this baseline pipeline
    image = cv2.normalize(
        image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)


    # Reduce noise
    denoised = cv2.GaussianBlur(
        image,
        (3,3),
        0
    )


    # Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit = 2.0,
        tileGridSize = (8,8)
     )
    enhanced = clahe.apply(denoised)

    return enhanced


def main():

    pairs = pd.read_csv(
        FOLDERS["inspection"] / "paired_dataset.csv"
    )

    for _, row in pairs.iterrows():

        image = tifffile.imread(
            row["image_path"]
        )

        processed = preprocess(image)

        tifffile.imwrite(
            FOLDERS["processed"] /
            f'{row["image_name"]}_processed.tif',
            processed
        )


if __name__ == "__main__":
    main()