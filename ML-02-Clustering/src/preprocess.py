
from pathlib import Path
import pandas as pd

# กำหนดตำแหน่งโฟลเดอร์หลัก
ROOT = Path(__file__).resolve().parents[1]

# กำหนดตำแหน่งไฟล์
INPUT_FILE = ROOT / "data" / "raw" / "features_raw.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "eeg_clean.csv"

# 1. อ่านข้อมูล
df = pd.read_csv(INPUT_FILE)

print("===== BEFORE CLEANING =====")
print("Shape:", df.shape)

# 2. ตรวจหาคอลัมน์ที่ว่างทั้งหมด
empty_columns = df.columns[df.isna().all()].tolist()

print("Empty columns:", empty_columns)

# 3. ลบเฉพาะคอลัมน์ที่ไม่มีข้อมูลเลย
df = df.dropna(axis=1, how="all")

# 4. ตรวจสอบว่าข้อมูลที่เหลือเป็นตัวเลข
df = df.apply(pd.to_numeric, errors="coerce")

# 5. ตรวจสอบค่าว่างที่อาจเหลืออยู่
missing = df.isna().sum().sum()

print("\n===== DATA VALIDATION =====")
print("Missing values:", missing)

if missing > 0:
    raise ValueError("พบค่าว่างในข้อมูล EEG กรุณาตรวจสอบก่อน")

# 6. บันทึกข้อมูลที่ทำความสะอาดแล้ว
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

# 7. แสดงผลลัพธ์
print("\n===== AFTER CLEANING =====")
print("Shape:", df.shape)
print("Removed columns:", empty_columns)
print("Saved to:", OUTPUT_FILE)

print("\nData cleaning completed!")
