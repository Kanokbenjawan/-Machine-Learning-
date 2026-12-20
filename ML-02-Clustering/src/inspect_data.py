
from pathlib import Path
import pandas as pd

# กำหนดตำแหน่งไฟล์ข้อมูล
file_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "features_raw.csv"

# อ่านข้อมูล CSV
df = pd.read_csv(file_path)

# 1. แสดงขนาดข้อมูล
print("\n===== DATA SHAPE =====")
print("จำนวนแถวและคอลัมน์:", df.shape)

# 2. แสดงชื่อคอลัมน์
print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

# 3. ตรวจสอบชนิดข้อมูล
print("\n===== DATA TYPES =====")
print(df.dtypes)

# 4. แสดงข้อมูลตัวอย่าง 5 แถว
print("\n===== FIRST 5 ROWS =====")
print(df.head().to_string())

# 5. ตรวจสอบค่าว่าง
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 6. สถิติพื้นฐาน
print("\n===== DESCRIPTIVE STATISTICS =====")
print(df.describe().to_string())
