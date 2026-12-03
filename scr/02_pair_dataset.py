import tifffile
import pandas as pd

from config import IMAGE_DIR, MASK_DIR, FOLDERS, MASK_SUFFIX

def get_image_files(folder):

    return sorted([
        path
        for path in folder.rglob("*")
        if path.suffix.lower() in [".tif", ".tiff"]
    ])


def normalize_stem(path):

    stem = path.stem

    if stem.endswith(MASK_SUFFIX):
        stem = stem[:-len(MASK_SUFFIX)]

    return stem


def main():

    images = get_image_files(IMAGE_DIR)
    masks = get_image_files(MASK_DIR)

    print("Original TIFF files:", len(images))
    print("Reference mask TIFF files:", len(masks))


    mask_lookup = {}

    for mask_path in masks:
        group = mask_path.parent.name.lower()
        key = (group, normalize_stem(mask_path))

        if key in mask_lookup:
            raise ValueError(
                f"Duplicate reference mask found: {key}"
            )

        mask_lookup[key] = mask_path

    records = []
    unmatched_images = []

    for image_path in images:
        group = image_path.parent.name.lower()
        key = (group, normalize_stem(image_path))

        if key not in mask_lookup:
            unmatched_images.append(str(image_path))
            continue

        mask_path = mask_lookup[key]

        original = tifffile.imread(image_path)
        mask = tifffile.imread(mask_path)

        if original.shape != mask.shape:
            print("\nDIMENSION MISMATCH:")
            print("Image:", image_path)
            print("Image shape:", original.shape)
            print("Mask:", mask_path)
            print("Mask shape:", mask.shape)
            continue

        records.append({
            "group": group,
            "image_name": image_path.name,
            "mask_name": mask_path.name,
            "image_path": str(image_path.resolve()),
            "mask_path": str(mask_path.resolve()),
            "image_shape": str(original.shape),
            "mask_shape": str(mask.shape)
        })

    df = pd.DataFrame(records)

    df.to_csv(
        FOLDERS["inspection"] / "paired_dataset.csv",
        index=False
    )

    print("\nPAIRED DATASET")
    print("Valid pairs:", len(records))
    print("Unmatched original images:", len(unmatched_images))

    if unmatched_images:
        print("\nUnmatched images:")
        for item in unmatched_images:
            print(item)

    if not df.empty:
        print("\nPairs by group:")
        print(df.groupby("group").size())

        print("\nPaired dataset:")
        print(df.head())



if __name__ == "__main__":
    main()


