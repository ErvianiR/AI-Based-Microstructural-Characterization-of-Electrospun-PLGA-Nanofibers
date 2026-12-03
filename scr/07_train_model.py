from pathlib import Path
import random
import importlib.util
import numpy as np 
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam

from config import (
    FOLDERS,
    MODEL_DIR,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    SEED
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
model_file = PROJECT_DIR / "scr" / "06_unet_model.py"


# Load U-Net module with numbered filename
if not model_file.exists():
    raise FileNotFoundError(
        f"U-Net model file not found: {model_file}"
    )

spec = importlib.util.spec_from_file_location(
    "unet_module",
    model_file
)

if spec is None or spec.loader is None:
    raise ImportError("Could not load U-Net module.")

unet_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unet_module)

UNet = unet_module.UNet


class PatchDataset(Dataset):

    def __init__(self, dataframe):

        self.data = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        row = self.data.iloc[idx]

        patch_path = Path(row["path"])

        if not patch_path.exists():
            raise FileNotFoundError(f"Patch file not found: {patch_path}")

        data = np.load(patch_path)

        image = data["image"].astype(
            np.float32
        ) / 255

        mask = data["mask"].astype(
            np.float32
        )

        image = torch.from_numpy(
            image.copy()
        ).unsqueeze(0)

        mask = torch.from_numpy(
            mask.copy()
        ).unsqueeze(0)

        return image, mask



def dice_loss(logits, targets):

    probabilities = torch.sigmoid(logits)

    intersection = (
        probabilities * targets
    ).sum(dim=(1, 2, 3))

    denominator = (
        probabilities.sum(dim=(1, 2, 3)) +
        targets.sum(dim=(1, 2, 3))
    )

    dice = (
        2 * intersection + 1e-6
    ) / (
        denominator + 1e-6
    )

    return 1 - dice.mean()



def run_epoch(model, loader, optimizer, device):

    training = optimizer is not None

    model.train(training)

    total_loss = 0
    total_samples = 0
    criterion = nn.BCEWithLogitsLoss()

    for images, masks in loader:

        images = images.to(device)
        masks = masks.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = (
                criterion(outputs, masks)
                + dice_loss(outputs, masks)
            )

            if training:
                loss.backward()
                optimizer.step()


        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        return float("inf")
    return total_loss / total_samples


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    manifest = pd.read_csv(
        FOLDERS["patches"] / "patch_manifest.csv"
    )

    required_columns = {"path", "split"}

    if not required_columns.issubset(manifest.columns):
        raise ValueError("Manifest must contain path and split columns.")
    
    train_df = manifest[
        manifest["split"] == "train"
    ]

    val_df = manifest[
        manifest["split"] == "val"
    ]

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if val_df.empty:
        raise ValueError("Validation dataset is empty.")

    print("Training patches:", len(train_df))
    print("Validation patches:", len(val_df))
    
    train_loader = DataLoader(
        PatchDataset(train_df),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        PatchDataset(val_df),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = UNet().to(device)

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_loss = float("inf")
    history = []

    for epoch in range(EPOCHS):

        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        val_loss = run_epoch(
            model,
            val_loader,
            None,
            device
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train: {train_loss:.4f} | "
            f"Validation: {val_loss:.4f}"
        )

        if val_loss < best_loss:

            best_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_unet.pth"
            )

    print("Best validation loss:", round(best_loss, 4))
    print("Best model saved:", MODEL_DIR / "best_unet.pth")


    pd.DataFrame(history).to_csv(
        FOLDERS["tables"] / "training_history.csv",
        index=False
    )


if __name__ == "__main__":
    main()

