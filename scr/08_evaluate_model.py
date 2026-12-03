import cv2
import numpy as np
import pandas as pd
import torch

from pathlib import Path
import importlib.util

from torch.utils.data import DataLoader
from skimage.filters import threshold_otsu

from config import (
    FOLDERS,
    MODEL_DIR,
    BATCH_SIZE
)


PROJECT_DIR = Path(__file__).resolve().parent.parent

model_file = PROJECT_DIR / "scr" / "06_unet_model.py"

spec = importlib.util.spec_from_file_location(
    "unet_module",
    model_file
)

if spec is None or spec.loader is None:
    raise ImportError("Could not load U-Net model module.")

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

UNet = module.UNet

def calculate_metrics(pred, target):

    pred = pred.astype(bool)
    target = target.astype(bool)

    tp = np.sum(pred & target)
    fp = np.sum(pred & ~target)
    fn = np.sum(~pred & target)

    dice = (
        2 * tp / (2 * tp + fp + fn + 1e-8)
    )

    iou = (
        tp / (tp + fp + fn + 1e-8)
    )

    precision = (
        tp / (tp + fp + 1e-8)
    )

    recall = (
        tp / (tp + fn + 1e-8)
    )

    f1 = (
        2 * precision * recall /
        (precision + recall + 1e-8)
    )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = UNet().to(device)

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "best_unet.pth",
            map_location = device
        )
    )

    model.eval()

    manifest = pd.read_csv(
        FOLDERS["patches"] / "patch_manifest.csv"
    )

    test_df = manifest[
        manifest["split"] == "test"
    ]

    if test_df.empty:
        raise ValueError("Test dataset is empty.")

    print("Test patches:", len(test_df))

    records = []

    for _, row in test_df.iterrows():

        data = np.load(row["path"])

        image = data["image"].astype(
            np.float32
        ) / 255

        target = data["mask"].astype(bool)

        tensor = torch.from_numpy(
            image.copy()
        ).float().unsqueeze(0).unsqueeze(0)

        tensor = tensor.to(device)

        with torch.no_grad():

            logits = model(tensor)

            pred = (
                torch.sigmoid(logits) > 0.5
            ).squeeze().cpu().numpy()


        # Classical Otsu baseline
        image_u8 = (
            image * 255
        ).astype(np.uint8)

        threshold = threshold_otsu(image_u8)

        otsu = image_u8 > threshold


        # Compare models
        ai_metrics = calculate_metrics(
            pred, target
        )

        otsu_metrics = calculate_metrics(
            otsu, target
        )

        records.append({
            "patch_id": row["patch_id"],
            "source_image": row["source_image"],
            **{
                "AI_" + k: v
                for k, v in ai_metrics.items()
            },
            **{
                "Otsu_" + k: v
                for k, v in otsu_metrics.items()
            }
        })

        # Save prediction
        cv2.imwrite(
            str(
                FOLDERS["predictions"] /
                f'{row["patch_id"]}_prediction.png'
            ),
            pred.astype(np.uint8) * 255
        )

    df = pd.DataFrame(records)

    df.to_csv(
        FOLDERS["tables"] / "evaluation_metrics.csv",
        index=False
    )

    print("\nTEST RESULTS")

    print(
        df.select_dtypes(
            include="number"
        ).mean()
    )



if __name__ == "__main__":
    main()
