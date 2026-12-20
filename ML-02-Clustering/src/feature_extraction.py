
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.integrate import trapezoid

# =====================================
# 1. กำหนดค่าพื้นฐาน
# =====================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "eeg_clean.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "eeg_features.csv"

FS = 128
BASELINE_SECONDS = 3
WINDOW_SECONDS = 1

SAMPLES_PER_WINDOW = FS * WINDOW_SECONDS
BASELINE_SAMPLES = FS * BASELINE_SECONDS

# ย่านความถี่ของ EEG
# DEAP preprocessed ใช้ช่วงความถี่ 4-45 Hz
BANDS = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45)
}

# =====================================
# 2. อ่านข้อมูล
# =====================================

df = pd.read_csv(INPUT_FILE)
signals = df.to_numpy(dtype=float)

# ตัดช่วง Baseline 3 วินาทีแรก
signals = signals[BASELINE_SAMPLES:, :]

n_samples, n_channels = signals.shape

n_windows = n_samples // SAMPLES_PER_WINDOW

print("===== FEATURE EXTRACTION =====")
print("Sampling rate:", FS, "Hz")
print("EEG channels:", n_channels)
print("Baseline removed:", BASELINE_SECONDS, "seconds")
print("Stimulus duration:", n_samples / FS, "seconds")
print("Number of windows:", n_windows)

# =====================================
# 3. Feature Extraction
# =====================================

all_features = []

for i in range(n_windows):

    start = i * SAMPLES_PER_WINDOW
    end = start + SAMPLES_PER_WINDOW

    segment = signals[start:end, :]

    # Time-domain features
    mean_abs = np.mean(np.abs(segment))
    std_value = np.mean(np.std(segment, axis=0))

    rms = np.mean(
        np.sqrt(np.mean(segment ** 2, axis=0))
    )

    line_length = np.mean(
        np.abs(np.diff(segment, axis=0))
    )

    # Frequency-domain features
    frequencies, psd = welch(
        segment,
        fs=FS,
        axis=0,
        nperseg=SAMPLES_PER_WINDOW
    )

    row = {
        "window": i + 1,
        "start_sec": BASELINE_SECONDS + start / FS,
        "end_sec": BASELINE_SECONDS + end / FS,
        "mean_abs": mean_abs,
        "std": std_value,
        "rms": rms,
        "line_length": line_length
    }

    # Calculate band power
    for band_name, (low, high) in BANDS.items():

        mask = (frequencies >= low) & (frequencies < high)

        band_power = trapezoid(
            psd[mask, :],
            x=frequencies[mask],
            axis=0
        )

        log_power = np.log10(
            np.mean(band_power) + 1e-12
        )

        row[f"{band_name}_power"] = log_power

    all_features.append(row)

# =====================================
# 4. Save results
# =====================================

features_df = pd.DataFrame(all_features)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
features_df.to_csv(OUTPUT_FILE, index=False)

print("\n===== FEATURE RESULT =====")
print("Feature shape:", features_df.shape)
print(features_df.head().to_string(index=False))

print("\nSaved to:", OUTPUT_FILE)
print("Feature extraction completed!")
