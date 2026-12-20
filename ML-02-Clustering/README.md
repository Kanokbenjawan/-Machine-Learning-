# EEG Clustering using K-Means

## 1. บทนำ (Introduction)

โครงงานนี้เป็นการศึกษาการจัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (Electroencephalography: EEG) ด้วยเทคนิค Machine Learning แบบ Unsupervised Learning โดยใช้อัลกอริทึม K-Means Clustering

วัตถุประสงค์คือศึกษารูปแบบและความคล้ายคลึงของสัญญาณ EEG โดยนำข้อมูลจากช่องสัญญาณสมอง 32 ช่องมาประมวลผล สกัดคุณลักษณะ (Feature Extraction) และใช้ K-Means เพื่อจัดกลุ่มข้อมูลตามความคล้ายคลึงกัน

นอกจากนี้ยังใช้ PCA (Principal Component Analysis) เพื่อลดมิติข้อมูลและแสดงผลการจัดกลุ่มเป็นกราฟ 2 มิติ

## 2. วัตถุประสงค์ (Objectives)

1. เพื่อศึกษาหลักการทำงานของ Clustering และ K-Means
2. เพื่อศึกษาการเตรียมและประมวลผลข้อมูล EEG
3. เพื่อสกัดคุณลักษณะสำคัญจากสัญญาณ EEG
4. เพื่อทดลองจัดกลุ่มข้อมูลด้วย K-Means ในจำนวนกลุ่มที่แตกต่างกัน
5. เพื่อประเมินและวิเคราะห์ประสิทธิภาพของการจัดกลุ่ม
6. เพื่อแสดงผลการทดลองในรูปแบบกราฟและตาราง

## 3. ชุดข้อมูล (Dataset)

ใช้ชุดข้อมูล EEG จาก Kaggle

Dataset: https://www.kaggle.com/datasets/samnikolas/eeg-dataset

ไฟล์ที่ใช้ในการทดลองคือ `features_raw.csv`

### รายละเอียดข้อมูลที่ตรวจสอบได้

| รายการ | รายละเอียด |
|---|---|
| จำนวนแถว | 8,064 |
| จำนวนช่องสัญญาณ EEG | 32 |
| Sampling Rate ที่ใช้ | 128 Hz |
| ระยะเวลาสัญญาณตาม Sampling Rate | 63 วินาที |
| ช่วง Baseline | 3 วินาที |
| ช่วงสัญญาณที่นำมาวิเคราะห์ | 60 วินาที |

ช่องสัญญาณ EEG ประกอบด้วย Fp1, AF3, F3, F7, FC5, FC1, C3, T7, CP5, CP1, P3, P7, PO3, O1, Oz, Pz, Fp2, AF4, Fz, F4, F8, FC6, FC2, Cz, C4, T8, CP6, CP2, P4, P8, PO4 และ O2

หมายเหตุ: การทดลองนี้ใช้ข้อมูลจากไฟล์ CSV ที่ดาวน์โหลดมาเพียงหนึ่งชุด ยังไม่ได้ใช้ข้อมูลครบทุกคนและทุก Trial ของชุดข้อมูลต้นฉบับ

## 4. เครื่องมือและไลบรารี (Tools and Libraries)

- Python 3.14.6
- Visual Studio Code
- NumPy: ใช้คำนวณข้อมูลตัวเลข
- Pandas: ใช้อ่านและจัดการข้อมูล CSV
- SciPy: ใช้วิเคราะห์และคำนวณคุณลักษณะของสัญญาณ
- Scikit-learn: ใช้สร้างโมเดล K-Means, StandardScaler และ PCA
- Matplotlib: ใช้สร้างกราฟ
- Seaborn: เตรียมไว้สำหรับการแสดงผลข้อมูลเพิ่มเติม

## 5. ขั้นตอนการดำเนินงาน (Methodology)

### 5.1 Data Loading

อ่านข้อมูลจากไฟล์ `features_raw.csv` ด้วย Pandas และตรวจสอบจำนวนแถว จำนวนคอลัมน์ ชนิดข้อมูล และค่าที่ขาดหายไป

ผลการตรวจสอบพบข้อมูลจำนวน 8,064 แถว และ 33 คอลัมน์ โดยมีคอลัมน์ `Unnamed: 32` ที่ไม่มีข้อมูลทั้งหมด

### 5.2 Data Cleaning

ลบคอลัมน์ `Unnamed: 32` ซึ่งเป็นคอลัมน์ว่างออกจากชุดข้อมูล

ผลลัพธ์หลังทำความสะอาด:
- จำนวนแถว 8,064 แถว
- จำนวนคอลัมน์ 32 คอลัมน์
- ไม่พบ Missing Values ในข้อมูลที่เหลือ

### 5.3 EEG Visualization

สร้างกราฟสัญญาณ EEG จากช่อง Fp1 เพื่อศึกษาลักษณะของสัญญาณตลอดการบันทึก และแสดงรายละเอียดของสัญญาณในช่วง 5 วินาทีแรก

### 5.4 Preprocessing and Feature Extraction

ใช้ Sampling Rate 128 Hz และตัดข้อมูล Baseline ในช่วง 3 วินาทีแรกออก

จากนั้นแบ่งข้อมูลที่เหลือ 60 วินาที เป็นช่วงละ 1 วินาที ได้ทั้งหมด 60 ช่วง

คำนวณคุณลักษณะของสัญญาณ EEG โดยนำข้อมูลจากทั้ง 32 ช่องมาคำนวณรวมกันในแต่ละช่วง ได้คุณลักษณะทั้งหมด 8 ตัว ได้แก่

**Time-domain Features**

1. Mean Absolute Amplitude: ค่าเฉลี่ยขนาดของสัญญาณ
2. Standard Deviation: ส่วนเบี่ยงเบนมาตรฐาน
3. Root Mean Square (RMS): ค่ารากที่สองของค่าเฉลี่ยกำลังสอง
4. Line Length: ปริมาณการเปลี่ยนแปลงของสัญญาณ

**Frequency-domain Features**

5. Theta Power: พลังงานในช่วง 4–8 Hz
6. Alpha Power: พลังงานในช่วง 8–13 Hz
7. Beta Power: พลังงานในช่วง 13–30 Hz
8. Gamma Power: พลังงานในช่วง 30–45 Hz

ใช้ Welch Power Spectral Density (PSD) ในการประมาณพลังงานของสัญญาณในแต่ละย่านความถี่ และแปลงเป็น Log Power

ผลลัพธ์คือข้อมูล 60 ตัวอย่าง มีคุณลักษณะ 8 ตัว และคอลัมน์กำกับเวลาและหมายเลขช่วง รวมเป็น 11 คอลัมน์

### 5.5 Feature Scaling

ใช้ StandardScaler จาก Scikit-learn เพื่อปรับมาตราส่วนของคุณลักษณะทั้ง 8 ตัวให้อยู่ในมาตรฐานเดียวกัน เพื่อให้การคำนวณระยะห่างของ K-Means เหมาะสม

### 5.6 K-Means Clustering

ใช้อัลกอริทึม K-Means เพื่อแบ่งกลุ่มข้อมูล EEG ตามความคล้ายคลึงกัน โดยทดลองจำนวนกลุ่ม 4 รูปแบบ ได้แก่

- K = 2
- K = 3
- K = 4
- K = 5

กำหนดพารามิเตอร์ดังนี้

| Parameter | Value |
|---|---|
| init | k-means++ |
| n_init | 20 |
| max_iter | 300 |
| random_state | 42 |

### 5.7 Model Evaluation

ประเมินผลการจัดกลุ่มโดยใช้ตัวชี้วัดที่เหมาะสมกับ Unsupervised Learning ได้แก่

- Inertia: วัดความกระจายของข้อมูลภายในกลุ่ม
- Silhouette Score: วัดความเหมาะสมของข้อมูลกับกลุ่ม
- Davies-Bouldin Index: วัดความคล้ายคลึงระหว่างกลุ่ม
- Calinski-Harabasz Score: วัดอัตราส่วนการกระจายระหว่างกลุ่มและภายในกลุ่ม

### 5.8 PCA Visualization

ใช้ PCA ลดมิติข้อมูลจาก 8 มิติ เหลือ 2 มิติ เพื่อแสดงผลการจัดกลุ่มในรูปแบบ Scatter Plot

## 6. ผลการทดลอง (Experimental Results)

### 6.1 ผลการเปรียบเทียบจำนวนกลุ่ม

ผลการทดลอง K-Means มีดังนี้

| K | Inertia | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---:|---:|---:|---:|---:|
| 2 | 246.2190 | 0.5019 | 0.8725 | 55.0701 |
| 3 | 177.2277 | 0.3485 | 1.0566 | 48.6888 |
| 4 | 136.7049 | 0.3641 | 0.9690 | 46.8760 |
| 5 | 108.7316 | 0.3067 | 0.9647 | 46.9499 |

จากผลการทดลองพบว่า K = 2 มีค่า Silhouette Score สูงที่สุด และมีค่า Davies-Bouldin ต่ำที่สุด รวมถึงมีค่า Calinski-Harabasz สูงที่สุดเมื่อเทียบกับจำนวนกลุ่มอื่นที่ทดลอง

จึงเลือก K = 2 เป็นจำนวนกลุ่มที่เหมาะสมที่สุดสำหรับการทดลองนี้

### 6.2 ผลการกระจายตัวของข้อมูล

เมื่อกำหนด K = 2 พบผลการจัดกลุ่มดังนี้

| Cluster | จำนวนตัวอย่าง | สัดส่วน |
|---|---:|---:|
| Cluster 0 | 48 | 80% |
| Cluster 1 | 12 | 20% |
| รวม | 60 | 100% |

ผลการจัดกลุ่มแสดงให้เห็นว่าข้อมูล EEG จำนวน 60 ช่วงถูกแบ่งออกเป็นสองกลุ่ม โดยกลุ่มที่ 0 มีจำนวน 48 ตัวอย่าง และกลุ่มที่ 1 มีจำนวน 12 ตัวอย่าง

### 6.3 ผลการวิเคราะห์ PCA

ผลการลดมิติข้อมูลด้วย PCA มีดังนี้

| Component | Explained Variance |
|---|---:|
| PC1 | 69.14% |
| PC2 | 15.28% |
| รวม | 84.42% |

เมื่อรวม PC1 และ PC2 สามารถอธิบายความแปรปรวนของข้อมูลได้ 84.42% ของข้อมูลเดิม จึงสามารถนำมาแสดงผลในรูปแบบกราฟ 2 มิติได้

## 7. สรุปผลการทดลอง (Conclusion)

จากการทดลองจัดกลุ่มข้อมูลคลื่นไฟฟ้าสมองด้วยอัลกอริทึม K-Means พบว่าสามารถแบ่งข้อมูล EEG จำนวน 60 ตัวอย่างออกเป็น 2 กลุ่มได้ โดย K = 2 ให้ผลการประเมินดีที่สุดเมื่อเทียบกับ K = 3, 4 และ 5 ตามตัวชี้วัดที่ใช้ในการทดลอง

นอกจากนี้ PCA สามารถลดมิติข้อมูลจาก 8 มิติ เหลือ 2 มิติ และอธิบายความแปรปรวนรวมได้ 84.42%

ผลการทดลองแสดงให้เห็นว่า K-Means สามารถค้นหารูปแบบความคล้ายคลึงของสัญญาณ EEG ในชุดข้อมูลที่นำมาทดลองได้ อย่างไรก็ตาม เนื่องจากข้อมูลที่ใช้มีเพียงหนึ่งชุดการบันทึกและไม่มีป้ายกำกับคะแนนอารมณ์ จึงยังไม่สามารถระบุได้ว่ากลุ่มที่ได้สัมพันธ์กับอารมณ์ประเภทใด และไม่สามารถใช้ยืนยันผลการตรวจวินิจฉัยทางการแพทย์ได้

## 8. ข้อจำกัดและแนวทางพัฒนา (Limitations and Future Work)

1. ควรเพิ่มจำนวนผู้เข้าร่วมและจำนวน Trial เพื่อให้มีข้อมูลสำหรับการวิเคราะห์มากขึ้น
2. ควรพิจารณาการปรับ Baseline โดยใช้ค่าเฉลี่ยของช่วง Baseline มาหักออกจากสัญญาณช่วงทดลอง แทนการตัดช่วง Baseline ออกเพียงอย่างเดียว
3. ควรพิจารณาคุณลักษณะแยกตามช่อง EEG เพื่อรักษาข้อมูลเชิงตำแหน่งของสมอง
4. ควรนำคะแนน Valence และ Arousal มาใช้เปรียบเทียบกับผลการจัดกลุ่ม หากมีข้อมูลกำกับที่ตรงกับ Trial
5. ควรทดลองเปรียบเทียบกับอัลกอริทึมจัดกลุ่มอื่น เช่น DBSCAN และ Hierarchical Clustering

## 9. วิธีติดตั้งและใช้งาน (Installation and Usage)

### 9.1 ติดตั้ง Python

ดาวน์โหลด Python จาก https://www.python.org/downloads/

### 9.2 ติดตั้งไลบรารี

เปิด Terminal ในโฟลเดอร์โปรเจกต์ และติดตั้งไลบรารีด้วยคำสั่ง

```powershell
python -m pip install -r requirements.txt
```

### 9.3 เตรียมชุดข้อมูล

ดาวน์โหลดไฟล์ `features_raw.csv` จาก Kaggle และนำไปวางไว้ใน

```text
data/raw/features_raw.csv
```

### 9.4 รันโปรแกรมตามลำดับ

```powershell
python src/inspect_data.py
python src/preprocess.py
python src/plot_eeg.py
python src/feature_extraction.py
python src/clustering.py
python src/visualization.py
```

### 9.5 ตรวจสอบผลลัพธ์

ผลลัพธ์จะถูกบันทึกไว้ในโฟลเดอร์

- `data/processed/`
- `results/`
- `figures/`

## 10. โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-02/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── inspect_data.py
│   ├── preprocess.py
│   ├── plot_eeg.py
│   ├── feature_extraction.py
│   ├── clustering.py
│   └── visualization.py
│
├── results/
│   ├── cluster_results.csv
│   ├── clustering_metrics.csv
│   └── pca_coordinates.csv
│
├── figures/
│   ├── eeg_fp1_full.png
│   ├── eeg_fp1_first5s.png
│   ├── kmeans_metrics.png
│   ├── pca_clusters.png
│   └── cluster_distribution.png
│
├── requirements.txt
├── flowchart.md
└── README.md
```

## 11. แหล่งข้อมูลอ้างอิง (References)

1. Kaggle: EEG Dataset  
   https://www.kaggle.com/datasets/samnikolas/eeg-dataset

2. DEAP Dataset: Database for Emotion Analysis using Physiological Signals  
   https://www.eecs.qmul.ac.uk/mmv/datasets/deap/

3. Scikit-learn Documentation: K-Means Clustering  
   https://scikit-learn.org/stable/modules/clustering.html#k-means

4. Scikit-learn Documentation: PCA  
   https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html

5. SciPy Documentation: Welch PSD  
   https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html

---

**หมายเหตุ:** ผลการทดลองในเอกสารนี้เป็นผลจากชุดข้อมูลและการตั้งค่าที่ระบุในโครงงาน ไม่ใช่ผลการวินิจฉัยโรคหรือการจำแนกอารมณ์ทางการแพทย์