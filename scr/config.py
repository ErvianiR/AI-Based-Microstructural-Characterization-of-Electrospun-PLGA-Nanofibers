from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
IMAGE_DIR = DATA_DIR / "raw"
MASK_DIR = DATA_DIR / "reference_masks"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"


FOLDERS = {
    "inspection": OUTPUT_DIR / "inspection",
    "processed": OUTPUT_DIR / "processed",
    "classical": OUTPUT_DIR / "classical_masks",
    "patches": OUTPUT_DIR / "patches",
    "predictions": OUTPUT_DIR / "predictions",
    "overlays": OUTPUT_DIR / "overlays",
    "figures": OUTPUT_DIR / "figures",
    "tables": OUTPUT_DIR / "tables"
}

for folders in FOLDERS.values():
    folders.mkdir(parents = True, exist_ok = True)

MODEL_DIR.mkdir(parents = True, exist_ok = True)

MASK_SUFFIX = "_BW"
MASK_FOREGROUND = "bright"

# Image parameters
PATCH_SIZE = 256
PATCH_STRIDE = 256

# Training parameters
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 0.0001

# Data splitting
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Physical calibration
# None means measurements remain in pixels. (Enter actual SEM micrometers per pixel.)

PIXEL_SIZE_UM = None

SEED = 42
