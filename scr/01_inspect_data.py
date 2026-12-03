from pathlib import Path
import numpy as np
import pandas as pd
import tifffile

from config import IMAGE_DIR, MASK_DIR, FOLDERS

def inspect_folder(folder, category):
    
    records = []

    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in {".tif", ".tiff"}:
            continue

        image = tifffile.imread(path)

        records.append({
            "filename" : path.name,
            "category" : category,
            "shape" : str(image.shape),
            "dtype" : str(image.dtype),
            "minimum_intensity": float(image.min()),
            "maximum_intensity": float(image.max()),
            "mean_intensity": float(image.mean()),
            "standard_deviation": float(image.std())
        })
        
    return records


def main():

    original = inspect_folder(
        IMAGE_DIR, "raw"
    )

    masks = inspect_folder(
        MASK_DIR, "reference_masks"
    )

    df = pd.DataFrame(original + masks)

    df.to_csv(
        FOLDERS["inspection"] / "dataset_summary.csv",
        index=False
    )

    print("\nDATASET INSPECTION")
    print("Original images:", len(original))
    print("Reference masks:", len(masks))

    print(df.head())


if __name__ == "__main__":
    main()
