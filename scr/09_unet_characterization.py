import cv2
import numpy  as np 
import pandas as pd

from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from config import (
    FOLDERS,
    PIXEL_SIZE_UM
)

def characterize_mask(mask, name):

    mask = mask.astype(bool)

    total_pixels = mask.size
    fiber_pixels = mask.sum()


    # Porosity and fiber fraction
    porosity = (1 - fiber_pixels / total_pixels) * 100

    fiber_fraction = (fiber_pixels / total_pixels) * 100


    # Skeleton-based thickness estimate
    skeleton = skeletonize(mask)
    distance = distance_transform_edt(mask)
    diameter_px = (2 * distance[skeleton])

    if PIXEL_SIZE_UM is not None:
        diameter = diameter_px * PIXEL_SIZE_UM
        skeleton_length = np.sum(skeleton) * PIXEL_SIZE_UM
        unit = "micrometers"

    else:
        diameter = diameter_px
        skeleton_length = np.sum(skeleton)
        unit = "pixels"

    if len(diameter) > 0:
        mean_diameter = np.mean(diameter)
        median_diameter = np.median(diameter)
        std_diameter = np.std(diameter)

    else:
        mean_diameter = np.nan
        median_diameter = np.nan
        std_diameter = np.nan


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
    manifest = pd.read_csv(FOLDERS["patches"] / "patch_manifest.csv")

    test = manifest[manifest["split"] == "test"]

    if test.empty:
        raise ValueError("Test dataset is empty.")
    
    results = []

    for _, row in test.iterrows():

        patch_id = str(row["patch_id"])

        # Use the U-Net predictions
        prediction_path = (
            FOLDERS["predictions"] /
            f'{row["patch_id"]}_prediction.png'
        )

        prediction = cv2.imread(
            str(prediction_path),
            cv2.IMREAD_GRAYSCALE
        )

        if prediction is None:
            print(f"Warning: Missing prediction: {prediction_path}")
            continue

        prediction = prediction > 127

        features = characterize_mask(
            prediction,
            "patch_id"
        )

        features["source_image"] = (row["source_image"])

        results.append(features)

    if not results:
        raise ValueError("No valid predictions were characterized.")


    df = pd.DataFrame(results)
    df.to_csv(FOLDERS["tables"] / "unet_microstructural_characterization.csv", index=False)

    
    print("\nU-Net-Predicted Masks Microstructure Characterization")
    print("Analyzed patches:", len(df))



if __name__ == "__main__":
    main()
