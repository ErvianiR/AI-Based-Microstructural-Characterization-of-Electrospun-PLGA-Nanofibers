import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from config import FOLDERS

def main():
    df = pd.read_csv(
        FOLDERS["tables"] /
        "reference_microstructural_characterization.csv"
    )

    features = [
        "porosity_percent",
        "fiber_fraction_percent",
        "mean_diameter",
        "median_diameter",
        "std_diameter",
        "global_orientation_deg",
        "skeleton_length"
    ]

    required = features + ["source_image", "group"]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns in characterization CSV: {missing}")


    # Identify Mono and Bimodal groups
    df["group"] = df["group"].astype(str).str.strip()
    df = df[df["group"].isin(["Mono", "Bimodal"])].copy()


    # covert features to numeric
    for column in features:
        df[column] = pd.to_numeric(df[column], errors = "coerce")
    
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    
    analysis_features = [
        "porosity_percent",
        "mean_diameter",
        "median_diameter",
        "std_diameter",
        "skeleton_length"
    ]

    X = df[analysis_features].copy()
 
    X = X.dropna(axis = 1, how = "all")
    X = X.loc[:, X.nunique(dropna = True) > 1]

    orientation_rad = np.deg2rad(df["global_orientation_deg"])
    X["orientation_sin2"] = np.sin(2 * orientation_rad)
    X["orientation_cos2"] = np.cos(2* orientation_rad)

    X = X.replace([np.inf, -np.inf], np.nan)
    
    valid = X.notna().all(axis = 1)
    X = X.loc[valid]

    metadata = df.loc[X.index, ["source_image", "group"]].copy()

    if len(X) < 4 or X.shape[1] < 2:
        raise ValueError("Insufficient valid samples for PCA")

    if len(X) <= X.shape[1]:
        print("WARNING: There are relatively few samples compared with the number of features.")


    # standarization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components = 2)
    components = pca.fit_transform(X_scaled)

    result = pd.DataFrame(
        components,
        columns = ["PC1", "PC2"],
        index = X.index
    )

    result["source_image"] = metadata["source_image"]
    result["group"] = metadata["group"]


    # KMeans
    kmeans = KMeans(
        n_clusters = 2,
        random_state = 42,
        n_init = 10
    )

    result["cluster"] = kmeans.fit_predict(X_scaled)
    result.to_csv(FOLDERS["tables"] / "pca_clustering.csv", index = False)

    variance = pd.DataFrame({
        "Principal_Component": ["PC1", "PC2"],
        "Explained_Variance_Ratio": pca.explained_variance_ratio_,
        "Explained_Variance_Percent": pca.explained_variance_ratio_ * 100
    })
    variance.to_csv(FOLDERS["tables"] / "pca_explained_variance.csv", index = False)

    loadings = pd.DataFrame(
        pca.components_.T,
        index=X.columns,
        columns=["PC1", "PC2"]
    )

    loadings.to_csv(FOLDERS["tables"] / "pca_feature_loadings.csv")



    # PCA visualization
    plt.figure(figsize = (9,7))
    sns.scatterplot(
        data = result,
        x = "PC1",
        y = "PC2",
        hue = "group",
        style = "group",
        s = 120
    )

    plt.title("PCA of Mono and Bimodal PLGA Nanofiber Microstructure")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.tight_layout()
    plt.savefig(FOLDERS["figures"] / "pca_mono_vs_bimodal.png", dpi = 300)
    plt.close()


    # PCA plot by KMeans cluster
    plt.figure(figsize=(9, 7))
    sns.scatterplot(
        data = result,
        x = "PC1",
        y = "PC2",
        hue = "cluster",
        palette = "viridis",
        s=120
    )

    plt.title("KMeans Clustering of Nanofiber Microstructure")
    plt.tight_layout()
    plt.savefig(FOLDERS["figures"] / "pca_kmeans_clusters.png", dpi = 300)
    plt.close()


    # correlation analysis
    correlation = X.corr()
    correlation.to_csv(FOLDERS["tables"] / "feature_correlation.csv")
    
    plt.figure(figsize = (10,8))
    sns.heatmap(
        correlation,
        annot = True,
        cmap = "coolwarm",
        fmt = ".2f",
        square = True
    )

    plt.title("Microstructure Feature Correlation")
    plt.tight_layout()
    plt.savefig(FOLDERS["figures"] / "correlation_matrix.png", dpi = 300)
    plt.close()


    # Group summary
    summary_data = df.loc[X.index, ["group"] + features]
    group_summary = (summary_data.groupby("group")[features].agg(["mean", "median", "std"]))
    group_summary.to_csv(FOLDERS["tables"] / "group_microstructure_summary.csv")

    print("Samples analysed:", result["group"].value_counts())
    print("Explained variance:", pca.explained_variance_ratio_)
    print("Group Summary:", group_summary)



if __name__ == "__main__":
    main()
