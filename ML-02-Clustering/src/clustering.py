
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# =====================================
# 1. กำหนดตำแหน่งไฟล์
# =====================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "eeg_features.csv"

SCALED_FILE = ROOT / "data" / "processed" / "eeg_scaled.csv"

RESULT_FILE = ROOT / "results" / "cluster_results.csv"

METRIC_FILE = ROOT / "results" / "clustering_metrics.csv"

FIGURE_DIR = ROOT / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)

# =====================================
# 2. โหลดข้อมูล Feature
# =====================================

df = pd.read_csv(INPUT_FILE)

# เลือกเฉพาะคุณลักษณะสำหรับจัดกลุ่ม
# ไม่เอา window และเวลาเข้าโมเดล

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

X = df[feature_columns]

# ตรวจสอบข้อมูล
if X.isnull().any().any():
    raise ValueError("พบ Missing Values")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("พบค่าที่ไม่ใช่ตัวเลขปกติ")

print("===== CLUSTERING =====")
print("Number of samples:", len(X))
print("Number of features:", len(feature_columns))

# =====================================
# 3. StandardScaler
# =====================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# บันทึกข้อมูลที่ผ่านการปรับสเกล
scaled_df = df[["window", "start_sec", "end_sec"]].copy()

for i, column in enumerate(feature_columns):
    scaled_df[column] = X_scaled[:, i]

scaled_df.to_csv(SCALED_FILE, index=False)

print("\nStandardScaler completed!")
print("Scaled data shape:", X_scaled.shape)

# =====================================
# 4. ทดลอง K-Means หลายค่า K
# =====================================

k_values = [2, 3, 4, 5]

metrics = []

cluster_results = df[
    ["window", "start_sec", "end_sec"]
].copy()

models = {}

for k in k_values:

    print(f"\nRunning K-Means with K = {k}")

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=300,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    models[k] = model

    # ประเมินผลการจัดกลุ่ม
    silhouette = silhouette_score(
        X_scaled, labels
    )

    dbi = davies_bouldin_score(
        X_scaled, labels
    )

    ch = calinski_harabasz_score(
        X_scaled, labels
    )

    metrics.append({
        "K": k,
        "Inertia": model.inertia_,
        "Silhouette": silhouette,
        "Davies_Bouldin": dbi,
        "Calinski_Harabasz": ch
    })

    # บันทึกผลการจัดกลุ่มแต่ละ K
    cluster_results[f"cluster_k{k}"] = labels

# =====================================
# 5. เลือก K เบื้องต้นจาก Silhouette
# =====================================

metrics_df = pd.DataFrame(metrics)

best_index = metrics_df["Silhouette"].idxmax()

best_k = int(metrics_df.loc[best_index, "K"])

cluster_results["selected_k"] = best_k

cluster_results["selected_cluster"] = (
    cluster_results[f"cluster_k{best_k}"]
)

# บันทึกผลลัพธ์
cluster_results.to_csv(RESULT_FILE, index=False)

metrics_df.to_csv(METRIC_FILE, index=False)

# =====================================
# 6. แสดงผล
# =====================================

print("\n===== EVALUATION RESULTS =====")
print(metrics_df.round(4).to_string(index=False))

print("\nBest K by Silhouette Score:", best_k)

print("\nCluster Distribution:")

print(
    cluster_results["selected_cluster"]
    .value_counts()
    .sort_index()
)

print("\nSaved files:")
print(SCALED_FILE)
print(RESULT_FILE)
print(METRIC_FILE)

# =====================================
# 7. สร้างกราฟประเมิน K
# =====================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Elbow Method
axes[0].plot(
    metrics_df["K"],
    metrics_df["Inertia"],
    marker="o"
)

axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia")
axes[0].set_xticks(k_values)
axes[0].grid(True)

# Silhouette Score
axes[1].plot(
    metrics_df["K"],
    metrics_df["Silhouette"],
    marker="o"
)

axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(k_values)
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "kmeans_metrics.png",
    dpi=150
)

plt.show()
plt.close()

print("\nK-Means Clustering completed!")
