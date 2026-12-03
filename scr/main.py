import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

SCRIPTS = [
    "01_inspect_data.py",
    "02_pair_dataset.py",
    "03_preprocessing.py",
    "04_segmentation.py",
    "05_prepare_dataset.py",
    "07_train_model.py",
    "06_unet_model.py",
    "08_evaluate_model.py",
    "09_unet_characterization.py",
    "10_reference_characterization.py",
    "11_ai_ref_comparison.py",
    "12_statistical_analysis.py",
    "13_visualization.py"
]


def main():
    print("BIOMATERIAL IMAGE ANALYSIS PIPELINE")

    for script in SCRIPTS:
        script_path = PROJECT_DIR / "scr" / script

        print("\nExecuting:", script)

        result = subprocess.run([sys.executable, str(script_path)],  cwd = PROJECT_DIR)

        if result.returncode != 0:
            print(f"\nERROR: {script} failed.")
            print(f"Exit code: {result.returncode}")
            raise SystemExit(result.returncode)

    print("ALL WORKFLOW STAGES COMPLETED")

if __name__ == "__main__":
    main()