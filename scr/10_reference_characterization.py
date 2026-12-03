
import cv2
import numpy as np
import pandas as pd

from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from config import (
    IMAGE_DIR,
    MASK_DIR,
    FOLDERS,
    PIXEL_SIZE_UM
)


def characterize_mask(mask):

    mask = mask.astype(bool)

    total_pixels = mask.size
    fiber_pixels = np.sum(mask)

    if total_pixels == 0:
        raise ValueError("Reference mask is empty.")

    # Porosity and fiber fraction
    porosity = (1 - fiber_pixels / total_pixels) * 100

    fiber_fraction = (fiber_pixels / total_pixels) * 100


    # Skeleton-based thickness estimate
    skeleton = skeletonize(mask)
    distance = distance_transform_edt(mask)
    diameter_px = 2 * distance[skeleton]

    if PIXEL_SIZE_UM is not None:
        diameter = diameter_px * PIXEL_SIZE_UM
        unit = "micrometers"
        pixel_length_scale = PIXEL_SIZE_UM

    else:
        diameter = diameter_px
        unit = "pixels"
        pixel_length_scale = 1.0

    if len(diameter) > 0:
        mean_diameter = np.mean(diameter)
        median_diameter = np.median(diameter)
        std_diameter = np.std(diameter)

    else:
        mean_diameter = np.nan
        median_diameter = np.nan
        std_diameter = np.nan

    # Approximate skeleton length with diagonal correction
    skeleton_length_px = np.sum(skeleton)

    diagonal_count = (
        np.sum(skeleton[:-1, :-1] & skeleton[1:, 1:])
        + np.sum(skeleton[:-1, 1:] & skeleton[1:, :-1])
    )

    skeleton_length = (
        skeleton_length_px
        + (np.sqrt(2) - 1) * diagonal_count
    ) * pixel_length_scale


    # Global skeleton orientation
    y, x = np.where(skeleton)
    if len(x) > 2:
        coordinates = np.column_stack([x, y])
        covariance = np.cov(coordinates, rowvar = False)
        values, vectors = np.linalg.eigh(covariance)
        vector = vectors[:, np.argmax(values)]
        orientation = (np.degrees(np.arctan2(vector[1], vector[0])) % 180)

    else:
        orientation = np.nan

    return {
        "total_pixels": total_pixels,
        "fiber_pixels": fiber_pixels,
        "porosity_percent": porosity,
        "fiber_fraction_percent": fiber_fraction,
        "mean_diameter": mean_diameter,
        "median_diameter": median_diameter,
        "std_diameter": std_diameter,
        "diameter_unit": unit,
        "skeleton_length": skeleton_length,
        "global_orientation_deg": orientation,
        "skeleton_pixels": len(diameter)
    }


def main():
    paired_file = FOLDERS["inspection"] / "paired_dataset.csv"

    if not paired_file.exists():
        raise FileNotFoundError(f"Paired dataset not found: {paired_file}")

    paired = pd.read_csv(paired_file)

    if "image_name" not in paired.columns:
        raise ValueError("image_name column is missing.")

    results = []

    for _, row in paired.iterrows():

        image_name = str(row["image_name"]).strip()
        image_stem = image_name.rsplit(".", 1)[0]
        image_extension = "." + image_name.rsplit(".", 1)[-1]

        mask_name = image_stem + "_BW" + image_extension

        group_folder = (
            "Bimodal"
            if "bimodal" in image_name.lower()
            or "biomodal" in image_name.lower()
            else "Mono"
            )
        
        image_path = IMAGE_DIR / group_folder / image_name
        mask_path = MASK_DIR / group_folder / mask_name

        print("\nChecking:")
        print("Image:", image_path)
        print("Mask:", mask_path)

        if not image_path.exists():
            print("WARNING: Original image not found.")
            continue

        if not mask_path.exists():
            print("WARNING: Reference mask not found.")
            continue

        original = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if original is None or mask is None:
            print("WARNING: Could not read image or mask.")
            continue

        if original.shape != mask.shape:
            print("WARNING: Image-mask dimensions do not match.")
            continue

        mask = mask > 127

        if not np.any(mask):
            print("WARNING: Mask contains no foreground pixels.")
            continue

        features = characterize_mask(mask)
        features["source_image"] = image_name
        filename = image_name.lower()

        if "bimodal" in filename or "biomodal" in filename:
            features["group"] = "Bimodal"

        else:
            features["group"] = "Mono"

        results.append(features)

        print("SUCCESS:", image_name)

    if not results:
        raise ValueError(
            "No reference masks were successfully analyzed. "
            "Check the printed file paths and CSV columns."
        )

    df = pd.DataFrame(results)
    df.to_csv(FOLDERS["tables"] / "reference_microstructural_characterization.csv", index=False)


    print("Total images analyzed:", len(df))

    print("\nImages per group:")
    print(df["group"].value_counts())

    print("\nMicrostructural measurements:")
    print(
        df[[
            "source_image",
            "group",
            "porosity_percent",
            "fiber_fraction_percent",
            "mean_diameter",
            "global_orientation_deg"
        ]].to_string(index=False)
    )

    

if __name__ == "__main__":
    main()
