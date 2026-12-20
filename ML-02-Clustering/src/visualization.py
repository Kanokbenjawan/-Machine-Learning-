
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA

# =====================================
# 1. กำหนดตำแหน่งไฟล์
# =====================================

ROOT = Path(__file__).resolve().parents[1]

SCALED_FILE = ROOT / "data" / "processed" / "eeg_scaled.csv"
RESULT_FILE = ROOT / "results" / "cluster_results.csv"

FIGURE_DIR = ROOT / "figures"
OUTPUT_FILE = ROOT / "results" / "pca_coordinates.csv"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# 2. โหลดข้อมูล
# =====================================

df = pd.read_csv(SCALED_FILE)
results = pd.read_csv(RESULT_FILE)

feature_columns = [
    "mean_abs",
    "std",
    "rms",
    "line_length",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power"
]

X = df[feature_columns].to_numpy()

# ใช้ผลการจัดกลุ่มจาก K-Means
labels = results["selected_cluster"].to_numpy()

selected_k = int(results["selected_k"].iloc[0])

if len(X) != len(labels):
    raise ValueError("จำนวนข้อมูลไม่ตรงกับผลการจัดกลุ่ม")

# =====================================
# 3. ลดมิติด้วย PCA
# =====================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X)

explained_variance = pca.explained_variance_ratio_

total_variance = explained_variance.sum()

print("===== PCA INFORMATION =====")
print("Original dimensions:", X.shape[1])
print("Reduced dimensions:", X_pca.shape[1])
print("PC1:", round(explained_variance[0] * 100, 2), "%")
print("PC2:", round(explained_variance[1] * 100, 2), "%")
print("Total explained variance:",
      round(total_variance * 100, 2), "%")

# =====================================
# 4. บันทึกพิกัด PCA
# =====================================

pca_df = pd.DataFrame({
    "window": df["window"],
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "cluster": labels
})

pca_df.to_csv(OUTPUT_FILE, index=False)

# =====================================
# 5. สร้างกราฟ PCA Clustering
# =====================================

plt.figure(figsize=(10, 7))

for cluster_id in sorted(set(labels)):

    mask = labels == cluster_id

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=f"Cluster {cluster_id}",
        s=65,
        alpha=0.8
    )

plt.title(f"K-Means Clustering with PCA (K={selected_k})")
plt.xlabel(
    f"PC1 ({explained_variance[0] * 100:.2f}%)"
)
plt.ylabel(
    f"PC2 ({explained_variance[1] * 100:.2f}%)"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "pca_clusters.png",
    dpi=150
)

plt.show()
plt.close()

# =====================================
# 6. สร้างกราฟจำนวนข้อมูลแต่ละกลุ่ม
# =====================================

cluster_counts = pd.Series(labels).value_counts().sort_index()

plt.figure(figsize=(8, 5))

plt.bar(
    cluster_counts.index.astype(str),
    cluster_counts.values
)

plt.title("Number of EEG Windows in Each Cluster")
plt.xlabel("Cluster")
plt.ylabel("Number of Windows")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "cluster_distribution.png",
    dpi=150
)

plt.show()
plt.close()

print("\n===== VISUALIZATION COMPLETED =====")
print("PCA graph saved successfully!")
print("Cluster distribution graph saved!")
print("PCA coordinates saved to:", OUTPUT_FILE)
