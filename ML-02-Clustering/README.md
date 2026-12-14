# การจัดกลุ่ม EEG ด้วยชุดข้อมูล DEAP-derived จาก Kaggle

โปรเจกต์นี้สำรวจรูปแบบสัญญาณ EEG ที่ไม่มีป้ายกำกับจาก [samnikolas/eeg-dataset บน Kaggle](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) โดยสกัดคุณลักษณะย่านความถี่ แล้วจัดกลุ่มด้วย K-Means และใช้ PCA เพื่อแสดงผล.

> หน้า Kaggle แสดงไฟล์ `features_raw.csv` เพียงไฟล์เดียว และ metadata ระบุ license เป็น `Unknown`. ไฟล์มีช่องสัญญาณ EEG 32 ช่อง แต่ไม่มี label อารมณ์, participant ID หรือ trial ID. ดังนั้นโครงการนี้ไม่อ้างว่าสามารถระบุอารมณ์หรือพฤติกรรมได้ และไม่สามารถคำนวณ ARI, NMI หรือ purity ได้. ไฟล์ EEG ดิบถูกยกเว้นจาก GitHub; โปรดดาวน์โหลดและใช้ตามเงื่อนไขของ Kaggle.

## ชุดข้อมูลและการทดลอง

| รายการ | ค่า |
| --- | --- |
| ชุดข้อมูล | [Kaggle: EEG Dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) ซึ่งระบุว่าอ้างอิง DEAP |
| ไฟล์นำเข้า | `data/raw/features_raw.csv` (ดาวน์โหลดแยกและไม่รวมใน Git) |
| ขนาดที่ตรวจพบ | 8,064 ตัวอย่างตามเวลา × EEG 32 ช่อง |
| ความถี่สุ่ม | 128 Hz ตามรูปแบบข้อมูล DEAP ที่ผ่านการลดอัตราสุ่ม |
| Baseline | ตัด 3 วินาทีแรก (384 ตัวอย่าง) |
| การแบ่ง epoch | 15 epoch ของช่วงกระตุ้น ไม่ทับซ้อนกัน epoch ละ 4 วินาที (512 ตัวอย่าง) |
| การกรอง | Butterworth band-pass 1–45 Hz และคัด artifact เบื้องต้นจาก peak-to-peak |
| คุณลักษณะ | log relative power ของ delta, theta, alpha, beta และ gamma ในแต่ละช่อง (160 คุณลักษณะต่อ epoch) |
| การปรับสเกล | StandardScaler |
| การจัดกลุ่ม | K-Means, random seed 7; ค่าเริ่มต้น k=3 และเปรียบเทียบกับ k=2 |
| การประเมิน | Silhouette และ Davies–Bouldin ซึ่งเป็นคะแนนภายใน ไม่มี ground-truth evaluation |
| การแสดงผล | ลดมิติเป็น 2 มิติด้วย PCA เพื่อแสดงผลเท่านั้น |

ตัวโหลดตรวจจำนวนแถวและชื่อช่องจาก CSV. การกำหนด 128 Hz และ baseline 3 วินาทีอิงรูปแบบ DEAP; หากเปลี่ยนไฟล์นำเข้า โปรดตรวจสอบสมมติฐานเหล่านี้ก่อน.

## โครงสร้างโปรเจกต์

```text
ML-02-Clustering/
├── k_cluster_run.py          # รันการจัดกลุ่ม แล้วเรียกโค้ดสร้างกราฟ
├── src/
│   ├── eeg_clustering.py     # อ่าน CSV, แบ่งช่วง, สกัดคุณลักษณะ, จัดกลุ่ม, ประเมินผล
│   └── plot_results.py       # สร้างกราฟเมื่อสั่งรัน
├── data/raw/                 # วาง features_raw.csv ที่นี่ (ไม่รวมใน Git)
├── outputs/                  # ผลวิเคราะห์ CSV/JSON
├── figures/kaggle/           # กราฟ PNG ที่สคริปต์สร้าง
├── requirements.txt
└── README.md
```

ไฟล์สคริปต์และข้อมูล Bonn จากโปรเจกต์ตัวอย่างเดิมยังอยู่ในเครื่อง แต่ถูกยกเว้นจาก Git ด้วย `.gitignore` และไม่ได้ใช้ใน pipeline ของ Kaggle นี้.

`k_mean.py` เป็น entry point แยกตามโครงสร้างของอาจารย์ ส่วนการทำงานหลักอยู่ใน `src/eeg_clustering.py` เพื่อไม่ทำสำเนาโค้ด K-Means.

## ติดตั้งและดาวน์โหลดข้อมูล

เปิด PowerShell ที่โฟลเดอร์โปรเจกต์ แล้วติดตั้งแพ็กเกจ:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ดาวน์โหลด `features_raw.csv` จาก Kaggle แล้ววางที่ `data/raw/features_raw.csv`. หรือใช้ Kaggle CLI ที่ตั้งค่าบัญชีแล้ว:

```powershell
python -m pip install kaggle
kaggle datasets download -d samnikolas/eeg-dataset -p data/raw --unzip
```

## วิธีรัน

รัน pipeline ทั้งหมด รวมการสร้างกราฟ:

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

หากต้องการรันเฉพาะขั้นตอนจัดกลุ่ม K-Means โดยยังไม่สร้างกราฟ:

```powershell
.\.venv\Scripts\python.exe k_mean.py
```

สร้างกราฟจากผลวิเคราะห์ที่มีอยู่:

```powershell
.\.venv\Scripts\python.exe src/plot_results.py
```

สคริปต์กราฟจะบันทึกภาพ 3 รูปใน `figures/kaggle/`: `1_raw_signal.png`, `2_elbow.png` และ `3_cluster_pca.png`.

### ภาพผลการวิเคราะห์

**สัญญาณ EEG ตัวอย่าง**

![สัญญาณจาก 4 ช่องใน epoch แรกหลังตัด baseline](figures/kaggle/1_raw_signal.png)



**Elbow และ Silhouette**

![Inertia และ Silhouette สำหรับ k ตั้งแต่ 2 ถึง 8](figures/kaggle/2_elbow.png)

**PCA แสดงผล K-Means**

![PCA เทียบการจัดกลุ่มที่ k เท่ากับ 2 และ 3](figures/kaggle/3_cluster_pca.png)

## ผลจากไฟล์ Kaggle ที่ใช้ทดลอง

| โมเดล | จำนวนสมาชิกแต่ละกลุ่ม | Silhouette ↑ | Davies–Bouldin ↓ |
| --- | ---: | ---: | ---: |
| K-Means, k=2 | 4, 11 | 0.365 | 0.921 |
| K-Means, k=3 | 4, 5, 6 | 0.239 | 1.317 |

ใน 15 epoch นี้ k=2 มีคะแนนภายในดีกว่า k=3. เป็นผลเชิงพรรณนาจาก CSV ไฟล์เดียว ไม่ได้ยืนยันหมวดหมู่ด้านพฤติกรรมหรืออารมณ์. กราฟ elbow แสดงคะแนนของ k=2 ถึง k=8.

## ไฟล์ผลลัพธ์

- `outputs/cluster_assignments.csv`: index ของ epoch และ cluster ที่กำหนดสำหรับ k=3.
- `outputs/pca_embedding.csv`: พิกัด PCA 2 มิติของแต่ละ epoch.
- `outputs/bandpower_features.csv`: คุณลักษณะ 160 มิติต่อ epoch.
- `outputs/metrics.json`: ขนาดข้อมูล จำนวนสมาชิกแต่ละกลุ่ม และคะแนนประเมินภายใน.
- `figures/kaggle/*.png`: กราฟที่สร้างจาก `src/plot_results.py`.

## ข้อจำกัด

- หมายเลข cluster เป็นเพียงรหัส; cluster 0 ไม่มีความหมายว่าเป็นสภาวะจิตใจชนิดใด.
- CSV ที่ดาวน์โหลดไม่มี rating หรือ class label. แม้การทดลอง DEAP ต้นฉบับมี rating แต่ไฟล์ Kaggle นี้ไม่มีข้อมูลดังกล่าว.
- เกณฑ์ artifact และย่านความถี่เป็นค่าตั้งต้นเพื่อการสำรวจ ไม่ใช่คำแนะนำการเตรียมสัญญาณทางคลินิก.
- Silhouette และ Davies–Bouldin ประเมินรูปทรงของกลุ่มเท่านั้น. ควรตรวจสอบกับข้อมูลที่มี annotation ของผู้เข้าร่วมและ trial ก่อนตีความพฤติกรรม.

