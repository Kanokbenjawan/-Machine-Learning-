# ML-03 Classification: ECG Classification using Decision Tree

## 1. ข้อมูลโครงงาน (Project Overview)

โครงงานนี้เป็นส่วนหนึ่งของรายวิชา Machine Learning หัวข้อ Classification โดยนำอัลกอริทึม Decision Tree มาใช้ในการจำแนกประเภทสัญญาณคลื่นไฟฟ้าหัวใจ (Electrocardiogram: ECG)

วัตถุประสงค์ของโครงงานคือศึกษาการทำงานของ Machine Learning ในการจำแนกข้อมูลออกเป็นกลุ่มต่าง ๆ และเปรียบเทียบประสิทธิภาพของโมเดล Decision Tree ระหว่างแบบปกติ (Normal) และแบบปรับน้ำหนักข้อมูล (Balanced)

## 2. วัตถุประสงค์ (Objectives)

1. เพื่อศึกษาการทำงานของอัลกอริทึม Decision Tree สำหรับงาน Classification
2. เพื่อศึกษาการนำ Dataset สัญญาณคลื่นไฟฟ้าหัวใจมาใช้ในการเรียนรู้ของ Machine Learning
3. เพื่อฝึกการเตรียมข้อมูลและการแบ่งข้อมูลสำหรับ Training และ Testing
4. เพื่อเปรียบเทียบประสิทธิภาพของโมเดล Normal Decision Tree และ Balanced Decision Tree
5. เพื่อศึกษาผลกระทบของปัญหาข้อมูลไม่สมดุล (Class Imbalance) ต่อการจำแนกประเภทข้อมูล

## 3. Dataset

ใช้ชุดข้อมูล Heartbeat Dataset จาก Kaggle โดยผู้จัดทำชุดข้อมูลคือ Shayan Fazeli

แหล่งข้อมูล: https://www.kaggle.com/datasets/shayanfazeli/heartbeat

ไฟล์ที่ใช้ในการทดลอง:
- `mitbih_train.csv` ข้อมูลสำหรับฝึกโมเดล
- `mitbih_test.csv` ข้อมูลสำหรับทดสอบโมเดล

รายละเอียดของข้อมูล:
- จำนวนคอลัมน์ทั้งหมด 188 คอลัมน์
- Features จำนวน 187 คอลัมน์ เป็นค่าของสัญญาณ ECG
- Label จำนวน 1 คอลัมน์ เป็นประเภทของสัญญาณ
- มีทั้งหมด 5 Classes ได้แก่ Label 0–4

### ความหมายของ Label

| Label | ประเภท |
|---|---|
| 0 | Normal |
| 1 | Supraventricular ectopic beat |
| 2 | Ventricular ectopic beat |
| 3 | Fusion beat |
| 4 | Unknown beat |

## 4. Data Exploration

ทำการสำรวจข้อมูลก่อนนำไปฝึกโมเดล โดยตรวจสอบรายละเอียดดังนี้

- จำนวนแถวและคอลัมน์ของ Dataset
- ข้อมูลตัวอย่าง 5 แถวแรก
- ตรวจสอบ Missing Values
- ตรวจสอบข้อมูลซ้ำ (Duplicate Data)
- ตรวจสอบค่าต่ำสุดและค่าสูงสุดของ Features
- ตรวจสอบการกระจายตัวของข้อมูลในแต่ละ Label

ผลการตรวจสอบพบว่า:
- Training Dataset มีข้อมูล 87,554 แถว และ 188 คอลัมน์
- Testing Dataset มีข้อมูล 21,892 แถว และ 188 คอลัมน์
- ไม่พบ Missing Values
- ไม่พบ Duplicate Rows
- ค่า Features อยู่ในช่วง 0–1

นอกจากนี้พบว่าจำนวนข้อมูลในแต่ละ Label ไม่เท่ากัน โดย Label 0 มีจำนวนข้อมูลมากที่สุด และ Label 3 มีจำนวนข้อมูลน้อยที่สุด จึงเกิดปัญหา Class Imbalance

## 5. Data Preparation

ขั้นตอนการเตรียมข้อมูลประกอบด้วย

1. อ่านข้อมูลจากไฟล์ CSV ด้วย Pandas
2. แยก Features และ Label ออกจากกัน
3. กำหนดข้อมูล Training สำหรับฝึกโมเดล
4. กำหนดข้อมูล Testing สำหรับประเมินประสิทธิภาพของโมเดล

เนื่องจาก Features มีค่าอยู่ในช่วง 0–1 อยู่แล้ว และ Decision Tree ไม่จำเป็นต้องใช้การปรับสเกลข้อมูลเพิ่มเติม จึงไม่ได้ทำ Feature Scaling

## 6. Algorithm: Decision Tree

Decision Tree เป็นอัลกอริทึม Machine Learning ที่ใช้หลักการตัดสินใจในรูปแบบต้นไม้ โดยแบ่งข้อมูลออกเป็นเงื่อนไขย่อย ๆ จนสามารถจำแนกข้อมูลออกเป็นประเภทต่าง ๆ ได้

ในโครงงานนี้เลือกใช้ Decision Tree เนื่องจากเป็นอัลกอริทึมที่เข้าใจหลักการทำงานได้ง่าย และสามารถนำมาใช้กับปัญหา Classification ที่มีหลาย Classes ได้

### โมเดลที่ใช้ในการทดลอง

**1. Normal Decision Tree**

เป็นโมเดล Decision Tree แบบปกติ โดยไม่มีการกำหนดน้ำหนักเพิ่มเติมให้แต่ละ Class

**2. Balanced Decision Tree**

เป็นโมเดล Decision Tree ที่กำหนด `class_weight='balanced'` เพื่อปรับน้ำหนักให้แต่ละ Class ตามจำนวนข้อมูล โดยช่วยให้โมเดลคำนึงถึง Class ที่มีจำนวนตัวอย่างน้อยมากขึ้น

## 7. Model Evaluation

ใช้ตัวชี้วัดในการประเมินประสิทธิภาพของโมเดล ดังนี้

- Accuracy: สัดส่วนการทำนายที่ถูกต้องจากข้อมูลทั้งหมด
- Precision: ความถูกต้องของผลการทำนายว่าเป็น Class ที่กำหนด
- Recall: ความสามารถในการตรวจจับข้อมูลจริงของแต่ละ Class
- F1-score: ค่าที่รวมความสมดุลระหว่าง Precision และ Recall
- Confusion Matrix: ตารางแสดงผลการทำนายถูกและผิดของแต่ละ Class

เนื่องจาก Dataset มีจำนวนข้อมูลในแต่ละ Class ไม่เท่ากัน จึงพิจารณาค่า Macro Average ร่วมกับ Accuracy เพื่อให้เห็นประสิทธิภาพของโมเดลในแต่ละ Class ได้เหมาะสมยิ่งขึ้น

## 8. Experimental Results

ผลการทดลองเปรียบเทียบโมเดลทั้งสองบน Testing Dataset

| Evaluation Metric | Normal Decision Tree | Balanced Decision Tree |
|---|---:|---:|
| Accuracy | 95.27% | 95.45% |
| Macro Precision | 79.19% | 80.74% |
| Macro Recall | 79.58% | 80.40% |
| Macro F1-score | 79.38% | 80.56% |

### ผลการเปรียบเทียบ

จากผลการทดลองพบว่า Balanced Decision Tree มีค่า Accuracy สูงกว่า Normal Decision Tree เล็กน้อย โดยเพิ่มจาก 95.27% เป็น 95.45%

นอกจากนี้ Balanced Decision Tree ยังมีค่า Macro Precision, Macro Recall และ Macro F1-score สูงกว่าโมเดลปกติ

เมื่อพิจารณาราย Class พบว่า Balanced Decision Tree ช่วยเพิ่ม Recall ของ Label 1 จาก 0.63 เป็น 0.66 และ Label 3 จาก 0.57 เป็น 0.59 อย่างไรก็ตาม Recall ของ Label 2 ลดลงเล็กน้อยจาก 0.87 เป็น 0.86 ส่วน Label 4 มีค่าเท่าเดิมที่ 0.94

## 9. Conclusion

จากการทดลองนำอัลกอริทึม Decision Tree มาใช้จำแนกประเภทสัญญาณคลื่นไฟฟ้าหัวใจ พบว่าโมเดลทั้งสองสามารถจำแนกข้อมูลได้ด้วย Accuracy มากกว่า 95%

เมื่อเปรียบเทียบ Normal Decision Tree กับ Balanced Decision Tree พบว่าโมเดล Balanced มีประสิทธิภาพโดยรวมดีกว่าเล็กน้อย โดยเฉพาะค่า Macro Precision, Macro Recall และ Macro F1-score

การทดลองนี้แสดงให้เห็นว่าการจัดการปัญหา Class Imbalance ด้วยการกำหนดน้ำหนักให้แต่ละ Class สามารถช่วยปรับปรุงผลการจำแนกข้อมูลบางกลุ่มได้ อย่างไรก็ตามยังมีบาง Class ที่โมเดลจำแนกได้ไม่ดีเท่ากลุ่มอื่น

ดังนั้น Balanced Decision Tree จึงเป็นโมเดลที่ให้ผลการทดลองโดยรวมดีกว่าในการทดลองครั้งนี้

**หมายเหตุ:** โครงงานนี้เป็นการศึกษาและทดลอง Machine Learning จาก Dataset ไม่ใช่ระบบสำหรับใช้วินิจฉัยโรคหรือทดแทนการประเมินโดยบุคลากรทางการแพทย์

## 10. Installation and Usage

### Requirements

- Python
- pandas
- numpy
- matplotlib
- scikit-learn

### ติดตั้ง Library

```bash
py -m pip install pandas numpy matplotlib scikit-learn
```

### วิธีรันโปรแกรม

1. ดาวน์โหลดหรือ Clone Repository
2. เปิดโฟลเดอร์โปรเจกต์ด้วย Visual Studio Code
3. ตรวจสอบว่าไฟล์ Dataset อยู่ในโฟลเดอร์ `dataset`
4. เปิด Terminal ใน VS Code
5. รันคำสั่ง

```bash
py main.py
```

## 11. Project Structure

```text
ML-03-Classification-ECG/
│
├── dataset/
│   ├── mitbih_train.csv
│   └── mitbih_test.csv
│
├── main.py
├── README.md
└── flowchart.md
```

## 12. Tools and Technologies

- Python: ภาษาที่ใช้พัฒนาโปรแกรม
- Pandas: ใช้จัดการและสำรวจข้อมูล
- NumPy: ใช้จัดการข้อมูลเชิงตัวเลข
- Matplotlib: ใช้สร้างกราฟแสดงผลข้อมูล
- Scikit-learn: ใช้สร้างและประเมินโมเดล Machine Learning
- Visual Studio Code: โปรแกรมสำหรับเขียนและพัฒนาโค้ด
- GitHub: ใช้จัดเก็บและเผยแพร่โครงงาน