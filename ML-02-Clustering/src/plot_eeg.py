
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# กำหนดโฟลเดอร์หลักของโปรเจกต์
ROOT = Path(__file__).resolve().parents[1]

# ไฟล์ข้อมูลที่ผ่านการทำความสะอาดแล้ว
DATA_FILE = ROOT / "data" / "processed" / "eeg_clean.csv"

# โฟลเดอร์สำหรับบันทึกรูปภาพ
FIGURE_DIR = ROOT / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# ความถี่ในการเก็บข้อมูล
SAMPLING_RATE = 128

# เลือกช่องสัญญาณที่ต้องการศึกษา
CHANNEL = "Fp1"

# อ่านข้อมูล
df = pd.read_csv(DATA_FILE)

# ตรวจสอบช่องสัญญาณ
if CHANNEL not in df.columns:
    raise ValueError(f"ไม่พบช่องสัญญาณ {CHANNEL}")

# สร้างแกนเวลา
time = np.arange(len(df)) / SAMPLING_RATE

# เลือกข้อมูลช่อง Fp1
signal = df[CHANNEL].to_numpy()

# แสดงข้อมูลพื้นฐาน
print("===== EEG SIGNAL INFORMATION =====")
print("Channel:", CHANNEL)
print("Number of samples:", len(signal))
print("Sampling rate:", SAMPLING_RATE, "Hz")
print("Duration:", round(len(signal) / SAMPLING_RATE, 2), "seconds")

# กราฟที่ 1: สัญญาณทั้งหมด
plt.figure(figsize=(14, 5))
plt.plot(time, signal, linewidth=0.6)

plt.title(f"EEG Signal - {CHANNEL} (Full Recording)")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (CSV units)")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURE_DIR / "eeg_fp1_full.png", dpi=150)
plt.show()

# กราฟที่ 2: สัญญาณ 5 วินาทีแรก
mask = time < 5

plt.figure(figsize=(14, 5))
plt.plot(time[mask], signal[mask], linewidth=0.8)

plt.title(f"EEG Signal - {CHANNEL} (First 5 Seconds)")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (CSV units)")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURE_DIR / "eeg_fp1_first5s.png", dpi=150)
plt.show()

print("\nEEG visualization completed!")
print("Saved graphs in:", FIGURE_DIR)
