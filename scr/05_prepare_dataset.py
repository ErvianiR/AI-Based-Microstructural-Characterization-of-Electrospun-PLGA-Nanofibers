import cv2
import numpy as np
import pandas as pd
import tifffile
from sklearn.model_selection import train_test_split

from config import (
    FOLDERS,
    PATCH_SIZE,
    PATCH_STRIDE,
    TRAIN_RATIO,
    VAL_RATIO,
    SEED,
    MASK_FOREGROUND
)

def load_mask(path):
    mask = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if mask is None:
        raise ValueError(f"Cannot load mask: {path}")

    if mask.ndim != 2:
        raise ValueError("Expected a 2D grayscale mask")


    # Binary reference mask
    mask = mask.astype(np.float32)

    if mask.max() > mask.min():
        mask = (
            (mask - mask.min()) /
            (mask.max() - mask.min())
        )

    mask = mask > 0.5

    if MASK_FOREGROUND == "dark":
        mask = ~mask

    return mask.astype(np.uint8)


def extract_patches(image, mask):

    patches = []

    h, w = image.shape

    for y in range(
        0, h - PATCH_SIZE + 1, PATCH_STRIDE
    ):

        for x in range(
            0, w - PATCH_SIZE + 1, PATCH_STRIDE
        ):

            img_patch = image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            mask_patch = mask[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            patches.append(
                (img_patch, mask_patch, x, y)
            )

    return patches


def main():

    pairs = pd.read_csv(
        FOLDERS["inspection"] / "paired_dataset.csv"
    )

    # Split original image IDs, not patches
    train_val, test = train_test_split(
        pairs,
        test_size = 0.15,
        random_state = SEED
    )

    train, val = train_test_split(
        train_val,
        test_size = 0.15 / 0.85,
        random_state = SEED
    )

    splits = {
        "train": train,
        "val": val,
        "test": test
    }

    manifest = []

    for split_name, split_df in splits.items():
        
        for _, row in split_df.iterrows():

            processed_path = (
                FOLDERS["processed"] /
                f'{row["image_name"]}_processed.tif'
            )

            image = tifffile.imread(processed_path)

            if image.ndim != 2:
                raise ValueError(
                    f"Invalid SEM image: {row['image_name']}, "
                    f"shape={image.shape}"
                )

            image = cv2.normalize(
                image.astype(np.float32),
                None, 
                0, 
                255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

            mask = load_mask(
                row["mask_path"]
            )

            if image.shape != mask.shape:
                raise ValueError(
                    f"Image-mask mismatch: {row['image_name']}, "
                    f"image={image.shape}, mask={mask.shape}"
                )

            patches = extract_patches(
                image, 
                mask
            )

            for i, (
                img_patch,
                mask_patch,
                x,
                y
            ) in enumerate(patches):

                patch_id = (
                    f'{row["image_name"]}_patch_{i}'
                )

                patch_path = (
                    FOLDERS["patches"] /
                    f"{patch_id}.npz"
                )

                np.savez_compressed(
                    patch_path,
                    image=img_patch,
                    mask=mask_patch
                )

                manifest.append({
                    "patch_id": patch_id,
                    "source_image": row["image_name"],
                    "split": split_name,
                    "x": x,
                    "y": y,
                    "path": str(patch_path)
                })

    pd.DataFrame(manifest).to_csv(
        FOLDERS["patches"] / "patch_manifest.csv",
        index=False
    )

    for name, df in splits.items():
        print(name, "original images:", len(df))


if __name__ == "__main__":
    main()
