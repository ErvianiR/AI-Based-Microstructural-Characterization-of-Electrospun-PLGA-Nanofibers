import cv2
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns
import tifffile
import re

from config import FOLDERS



def create_overlay(image, reference, prediction):

    image = np.asarray(image)
    reference = np.asarray(reference)
    prediction = np.asarray(prediction)

    # Convert image to grayscale
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    if image.dtype != np.uint8:
        image = cv2.normalize(
            image, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

    # Convert masks to binary
    if reference.max() <= 1:
        reference = reference > 0.5
    else:
        reference = reference > 127

    if prediction.max() <= 1:
        prediction = prediction > 0.5
    else:
        prediction = prediction > 127

    # Calculate overlap
    overlap = np.sum(reference & prediction)
    ref_pixels = np.sum(reference)
    pred_pixels = np.sum(prediction)

    print("Reference foreground pixels:", ref_pixels)
    print("Prediction foreground pixels:", pred_pixels)
    print("Overlapping pixels:", overlap)

    # Create overlay
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = base.copy()

    # Green = reference only
    overlay[reference & ~prediction] = [0, 255, 0]

    # Red = prediction only
    overlay[prediction & ~reference] = [0, 0, 255]

    # Yellow = overlap
    overlay[reference & prediction] = [0, 255, 255]

    result = cv2.addWeighted(
        base, 0.55, overlay, 0.45, 0
    )

    return result


def create_comparison():

    manifest = pd.read_csv(
        FOLDERS["patches"] / "patch_manifest.csv"
    )

    test = manifest[
        manifest["split"].astype(str).str.lower() == "test"
    ]

    successful = 0

    for _, row in test.iterrows():

        patch_id = str(row["patch_id"])

        # Load patch
        patch_path = FOLDERS["patches"] / str(row["path"])

        if not patch_path.exists():
            print("Missing patch:", patch_path)
            continue

        with np.load(patch_path) as data:
            image = data["image"]
            reference = data["mask"]
            

        # Load prediction
        prediction_path = (
            FOLDERS["predictions"] /
            f"{patch_id}_prediction.png"
        )

        prediction = cv2.imread(
            str(prediction_path),
            cv2.IMREAD_GRAYSCALE
        )

        if prediction is None:
            print("Missing prediction:", prediction_path)
            continue

        # Check dimensions
        if not (
            image.shape[:2]
            == reference.shape[:2]
            == prediction.shape[:2]
        ):
            print("Dimension mismatch:", patch_id)
            continue

        # Create binary masks for display
        reference_binary = (
            reference > 0.5
            if reference.max() <= 1
            else reference > 127
        )

        prediction_binary = (
            prediction > 0.5
            if prediction.max() <= 1
            else prediction > 127
        )

        # Generate overlay
        overlay = create_overlay(
            image, reference, prediction
        )

        # Safe filename for Windows
        safe_patch_id = re.sub(
            r'[^A-Za-z0-9._-]',
            "_",
            patch_id
        ).strip(" .")

        # Save overlay
        overlay_path = (
            FOLDERS["overlays"] /
            f"{safe_patch_id}_overlay.png"
        )

        if not cv2.imwrite(str(overlay_path), overlay):
            print("Could not save overlay:", overlay_path)
            continue

        # Four-panel comparison
        fig, axes = plt.subplots(
            1, 4, figsize=(20, 6)
        )

        axes[0].imshow(image, cmap="gray")
        axes[0].set_title("Original SEM Patch")

        axes[1].imshow(reference_binary, cmap="gray")
        axes[1].set_title("Reference Mask")

        axes[2].imshow(prediction_binary, cmap="gray")
        axes[2].set_title("U-Net Prediction")

        axes[3].imshow(
            cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        )
        axes[3].set_title("Segmentation Overlay")

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()

        output_path = (
            FOLDERS["figures"] /
            f"{safe_patch_id}_comparison.png"
        )

        print("Saving to:", repr(str(output_path)))

        try:
            plt.savefig(
                str(output_path),
                dpi=300,
                bbox_inches="tight"
            )
            successful += 1
            print("Saved comparison:", output_path)

        except OSError as error:
            print("Could not save comparison:", error)

        finally:
            plt.close(fig)

    print(
        f"Successfully generated {successful} comparison figures."
    )



def create_diameter_plot():
    path = (FOLDERS["tables"] / "reference_microstructural_characterization.csv")

    df = pd.read_csv(path)

    plt.figure(figsize = (9,6))

    sns.histplot(
        data = df,
        x = "mean_diameter",
        bins = 20,
        kde = True
    )

    plt.xlabel("Estimated Fiber Diameter (pixels)")
    plt.ylabel("Number of Images")
    plt.title("PLGA Nanofiber Diameter Distribution")

    plt.tight_layout()
    plt.savefig(FOLDERS["figures"] / "fiber_diameter_distribution.png", dpi = 300)
    plt.close()



def create_training_plot():
    path = (FOLDERS["tables"] / "training_history.csv")

    df = pd.read_csv(path)

    plt.figure(figsize = (8,5))
    plt.plot(
        df["epoch"],
        df["val_loss"],
        label="Validation"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("U-Net Training and Validation Learning Curve")

    plt.legend()
    plt.tight_layout()
    plt.savefig(FOLDERS["figures"] / "learning_curve.png", dpi = 300)
    plt.close()



def create_metric_plot():
    df = pd.read_csv(FOLDERS["tables"] / "evaluation_metrics.csv")

    columns = [
        "AI_dice",
        "Otsu_dice",
        "AI_iou",
        "Otsu_iou"
    ]

    summary = df[columns].mean()
    plot_df = summary.reset_index()

    plot_df.columns = ["Metric", "Score"]

    plt.figure(figsize = (10,6))

    sns.barplot(
        data = plot_df,
        x = "Metric",
        y = "Score"
    )

    plt.ylim(0,1)
    plt.title("Classical vs Deep Learning Segmentation")

    plt.tight_layout()
    plt.savefig(FOLDERS["figures"] / "segmentation_performance.png", dpi = 300)
    plt.close()



def main():
    FOLDERS["figures"].mkdir(parents=True, exist_ok=True)

    FOLDERS["overlays"].mkdir(parents=True, exist_ok=True)
    create_comparison()
    create_diameter_plot()
    create_training_plot()
    create_metric_plot()


if __name__ == "__main__":
    main()


    