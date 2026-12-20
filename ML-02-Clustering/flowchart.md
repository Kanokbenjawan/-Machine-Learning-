# Project Flowchart

```mermaid
flowchart TD
    A([เริ่มต้น]) --> B[โหลดข้อมูล EEG]
    B --> C[ตรวจสอบข้อมูล]
    C --> D[ทำความสะอาดข้อมูล]
    D --> E[ลบคอลัมน์ว่าง]
    E --> F[แสดงกราฟสัญญาณ EEG]
    F --> G[ตัด Baseline 3 วินาที]
    G --> H[แบ่งข้อมูลช่วงละ 1 วินาที]
    H --> I[Feature Extraction]
    I --> J[คำนวณคุณลักษณะ 8 รายการ]
    J --> K[StandardScaler]
    K --> L[K-Means Clustering]
    L --> M[ทดลอง K = 2, 3, 4, 5]
    M --> N[ประเมินผลโมเดล]
    N --> O[เลือก K = 2]
    O --> P[PCA ลดมิติข้อมูล]
    P --> Q[แสดงกราฟและบันทึกผล]
    Q --> R([สิ้นสุด])