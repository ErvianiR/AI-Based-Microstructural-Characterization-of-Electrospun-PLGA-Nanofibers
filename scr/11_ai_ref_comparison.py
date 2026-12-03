
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import FOLDERS

def axial_mean_deg(values):
    """Calculate mean orientation, accounting for 180-degree symmetry."""
    values = pd.to_numeric(values, errors="coerce").dropna()

    if len(values) == 0:
        return np.nan

    radians = np.deg2rad(values * 2)
    sin_mean = np.mean(np.sin(radians))
    cos_mean = np.mean(np.cos(radians))
    angle = np.rad2deg(np.arctan2(sin_mean, cos_mean)) / 2
    return angle % 180


def calculate_metrics(reference, predicted):
    """Calculate agreement metrics between reference and predicted (AI) measurements."""
    errors = predicted - reference
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    # MAPE is unsuitable when reference values are zero or near zero.
    nonzero = np.abs(reference) > 1e-10

    if np.any(nonzero):
        mape = np.mean(np.abs(errors[nonzero] / reference[nonzero])) * 100
    else:
        mape = np.nan

    correlation = (
        np.corrcoef(reference, predicted)[0, 1]
        if len(reference) >= 2
        and np.std(reference) > 0
        and np.std(predicted) > 0
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percent": mape,
        "Correlation": correlation,
        "Number_of_images": len(reference)
    }


def main():

    tables_dir = FOLDERS["tables"]
    figures_dir = FOLDERS["figures"]

    tables_dir.mkdir(parents = True, exist_ok = True)
    figures_dir.mkdir(parents = True, exist_ok = True)

    predicted_file = tables_dir / "unet_microstructural_characterization.csv"
    reference_file = (tables_dir / "reference_microstructural_characterization.csv")

    if not predicted_file.exists():
        raise FileNotFoundError(f"AI file not found: {predicted_file}")

    if not reference_file.exists():
        raise FileNotFoundError(f"Reference file not found: {reference_file}")

    predicted = pd.read_csv(predicted_file)
    reference = pd.read_csv(reference_file)

    required_columns = [
        "source_image",
        "mean_diameter",
        "median_diameter",
        "std_diameter",
        "global_orientation_deg"
    ]

    for column in required_columns:
        if column not in predicted.columns:
            raise ValueError(f"Missing AI column: {column}")

        if column not in reference.columns:
            raise ValueError(f"Missing reference column: {column}")

    # Check measurement units before comparison.
    if "diameter_unit" in predicted.columns and "diameter_unit" in reference.columns:
        ai_units = set(predicted["diameter_unit"].dropna().astype(str).str.lower())
        ref_units = set(reference["diameter_unit"].dropna().astype(str).str.lower())

        if ai_units != ref_units:
            raise ValueError(
                f"Diameter units do not match. Predicted (AI): {ai_units}, "
                f"Reference: {ref_units}"
            )

    
    numeric_features = [
        "mean_diameter",
        "median_diameter",
        "std_diameter",
        "global_orientation_deg"
    ]

    for column in numeric_features:
        predicted[column] = pd.to_numeric(predicted[column], errors="coerce")
        reference[column] = pd.to_numeric(
            reference[column], errors="coerce"
        )

    # Aggregate predicted (AI) patch measurements by original image.
    ai_grouped = predicted.groupby("source_image")
    ai_summary = ai_grouped[numeric_features].mean().reset_index()

    orientation = (
        ai_grouped["global_orientation_deg"]
        .apply(axial_mean_deg)
        .rename("global_orientation_deg")
        .reset_index()
    )

    ai_summary = ai_summary.drop(
        columns = ["global_orientation_deg"]
    ).merge(orientation, on = "source_image")

    
    comparison = pd.merge(
        ai_summary,
        reference,
        on = "source_image",
        how = "inner",
        suffixes = ("_AI", "_Reference")
    )

    if comparison.empty:
        raise ValueError(
            "No matching source_image values were found. "
            "Check the filenames in both CSV files."
        )


    comparison.to_csv(tables_dir / "predicted_and_reference_comparison.csv", index = False)

    print("\nMatched images:")
    print(comparison["source_image"].to_string(index = False))

    print("\nNumber of matched original images:", len(comparison))

    
    # Calculate agreement metrics.
    metrics_features = [
        "mean_diameter",
        "median_diameter",
        "std_diameter"
    ]

    results = []


    for feature in metrics_features:
        ref_values = comparison[f"{feature}_Reference"].to_numpy()
        ai_values = comparison[f"{feature}_AI"].to_numpy()

        valid = np.isfinite(ref_values) & np.isfinite(ai_values)

        if not np.any(valid):
            continue

        metrics = calculate_metrics(
            ref_values[valid],
            ai_values[valid]
        )

        metrics["Feature"] = feature
        results.append(metrics)


    metrics_df = pd.DataFrame(results)

    metrics_df.to_csv(tables_dir / "predicted_and_reference_metrics.csv", index = False)

    print("\nAI vs Reference Agreement Metrics:")
    print(metrics_df.to_string(index = False))


    # Generate scatter plots.
    for feature in metrics_features:
        ref_values = comparison[f"{feature}_Reference"].to_numpy()
        ai_values = comparison[f"{feature}_AI"].to_numpy()

        valid = np.isfinite(ref_values) & np.isfinite(ai_values)

        if not np.any(valid):
            continue

        x = ref_values[valid]
        y = ai_values[valid]

        plt.figure(figsize = (8,8))
        plt.scatter(x, y, s = 60)
        minimum = min(x.min(), y.min())
        maximum = max(x.max(), y.max())

        plt.plot(
            [minimum, maximum],
            [minimum, maximum],
            linestyle="--",
            label="Perfect agreement"
        )

        plt.xlabel("Reference measurement")
        plt.ylabel("AI measurement")
        plt.title(f"AI vs Reference: {feature}")
        plt.legend()
        plt.grid(alpha = 0.3)
        plt.tight_layout()

        plt.savefig(figures_dir / f"ai_reference_{feature}.png", dpi = 300)
        plt.close()



if __name__ == "__main__":
    main()
