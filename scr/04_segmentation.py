import cv2
import tifffile
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, remove_small_holes, closing, disk

from config import FOLDERS, MASK_FOREGROUND


def segment_otsu(image):
    threshold = threshold_otsu(image)

    if MASK_FOREGROUND == "bright":
        mask = image > threshold
    else:
        mask = image < threshold

    return clean_mask(mask)


def segment_adaptive(image):
    if MASK_FOREGROUND == "bright":
        threshold_type = cv2.THRESH_BINARY
    else:
        threshold_type = cv2.THRESH_BINARY_INV

    mask = cv2.adaptiveThreshold(
        image.astype(np.uint8),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        threshold_type,
        31,
        2
    )

    return clean_mask(mask > 0)

def clean_mask(mask):
    
    mask = remove_small_objects(
        mask.astype(bool),
        min_size = 20
    )

    mask = closing(
        mask,
        footprint = disk(2)
    )

    mask = remove_small_holes(
        mask,
        max_size = 20
    )

    return mask.astype(np.uint8)



def main():

    pairs = pd.read_csv(
        FOLDERS["inspection"] / "paired_dataset.csv"
    )

    for _, row in pairs.iterrows():

        image = tifffile.imread(
            row["image_path"]
        )

        processed_path = (
            FOLDERS["processed"] /
            f'{row["image_name"]}_processed.tif'
        )

        image = tifffile.imread(processed_path)

        otsu = segment_otsu(image)
        adaptive = segment_adaptive(image)

        tifffile.imwrite(
            FOLDERS["classical"] /
            f'{row["image_name"]}_otsu.tif',
            otsu * 255
        )

        tifffile.imwrite(
            FOLDERS["classical"] /
            f'{row["image_name"]}_adaptive.tif',
            adaptive * 255
        )

    
    print("Total images processed:", len(pairs))

        
if __name__ == "__main__":
    main()