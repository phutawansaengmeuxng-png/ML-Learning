# ML-02-Clustering
# การจัดกลุ่มสัญญาณ EEG ด้วย K-Means

โครงงานนี้นำสัญญาณ EEG จาก [EEG Dataset บน Kaggle](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) มาสกัดคุณลักษณะย่านความถี่และจัดกลุ่มด้วย K-Means โดยใช้ PCA แสดงผลเป็นกราฟ 2 มิติ

> ชุดข้อมูลที่ใช้ทดลองหลักไม่มี label อารมณ์/พฤติกรรม, participant ID หรือ trial ID จึงเป็นการจัดกลุ่มแบบไม่มีผู้สอน (unsupervised) ไม่สามารถยืนยันว่า cluster คืออารมณ์หรือพฤติกรรมใด และไม่สามารถคำนวณ ARI, NMI หรือ purity ได้ ไฟล์ดิบไม่รวมใน GitHub เนื่องจากเงื่อนไขสิทธิ์ของไฟล์บน Kaggle ระบุเป็น Unknown

## โครงสร้างโปรเจกต์

```text
ML-02-Clustering/
├── EEG-dataset/       # วาง features_raw.csv ที่ดาวน์โหลดจาก Kaggle
├── figures/           # กราฟที่สร้างจากโค้ด
├── results/           # CSV/JSON ผลการวิเคราะห์
├── README.md
├── evaluation.py      # คำนวณ Silhouette, Davies-Bouldin และเปรียบเทียบ k
├── k_cluster_run.py   # เรียก pipeline ทุกขั้นตอน
├── k_mean.py          # จัดกลุ่ม K-Means และบันทึกผล
├── load_data.py       # อ่าน CSV และแบ่งข้อมูลเป็น epoch
├── plot_result.py     # สร้างกราฟสัญญาณ, elbow และ PCA
├── preprocess.py      # กรองสัญญาณและสกัด band-power features
├── requirements.txt
└── tune_kmean.py      # ทดลองค่า k หลายค่าและบันทึกตารางคะแนน
```



## ชุดข้อมูลและการเตรียมข้อมูล

| ขั้นตอน | ค่าที่ใช้ |
| --- | --- |
| ไฟล์นำเข้า | [`features_raw.csv` — ดาวน์โหลดจาก Kaggle](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) 
| รูปร่างข้อมูลที่ตรวจพบ | 8,064 ตัวอย่างเวลา × 32 ช่องสัญญาณ |
| Sampling rate | 128 Hz (อิงรูปแบบ DEAP-derived; ควรตรวจสอบเมื่อเปลี่ยนไฟล์) |
| Baseline | ตัด 3 วินาทีแรก (384 ตัวอย่าง) |
| Epoch | แบ่งช่วงละ 4 วินาที (512 ตัวอย่าง) ได้ 15 epoch |
| Filtering | Butterworth band-pass 1–45 Hz |
| Artifact screening | คัด epoch ที่มี peak-to-peak สูงผิดปกติด้วยเกณฑ์ median/MAD |
| Features | log relative power ของ delta, theta, alpha, beta และ gamma ใน 32 ช่อง รวม 160 features/epoch |
| Scaling/Clustering | StandardScaler และ K-Means, random seed 7 |
| Evaluation | Silhouette (ค่าสูงดีกว่า) และ Davies-Bouldin (ค่าต่ำดีกว่า) |
| Visualization | PCA 2 มิติใช้เพื่อแสดงผลเท่านั้น |

สมมติฐานเรื่อง sampling rate และ baseline อิงรูปแบบ DEAP ที่ผู้เผยแพร่ระบุ หากใช้ไฟล์อื่นต้องตรวจสอบ metadata ก่อน

## ติดตั้ง

เปิด PowerShell ในโฟลเดอร์ `ML-02-Clustering` แล้วรัน:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ดาวน์โหลด `features_raw.csv` จาก [หน้า Kaggle](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) แล้ววางไว้ที่ `EEG-dataset/features_raw.csv` โฟลเดอร์นี้ใช้เก็บข้อมูลที่ดาวน์โหลดในเครื่อง และไม่นำไฟล์ดิบขึ้น GitHub

## วิธีใช้งาน

รันทุกขั้นตอนและสร้างกราฟ:

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

หรือสั่งทีละขั้นตอน:

```powershell
.\.venv\Scripts\python.exe k_mean.py
.\.venv\Scripts\python.exe tune_kmean.py
.\.venv\Scripts\python.exe plot_result.py
```

ไฟล์ผลลัพธ์อยู่ใน `results/` และรูปกราฟอยู่ใน `figures/` ได้แก่ `1_raw_signal.png`, `2_elbow.png` และ `3_cluster_pca.png`

## สรุปผลทดลอง

ผลจาก CSV ที่ใช้ในรอบทดลองเดิม (15 epoch):

| โมเดล | จำนวนข้อมูลในแต่ละคลัสเตอร์ | Silhouette ↑ | Davies-Bouldin ↓ |
| --- | ---: | ---: | ---: |
| K-Means, k=2 | 4, 11 | 0.365 | 0.921 |
| K-Means, k=3 | 4, 5, 6 | 0.239 | 1.317 |

สำหรับข้อมูลชุดทดลองนี้ k=2 มีคะแนนภายในดีกว่า k=3 แต่เป็นผลเชิงพรรณนาจากข้อมูลชุดเดียว ไม่ใช่ข้อสรุปด้านอารมณ์หรือพฤติกรรม กราฟ elbow แสดงค่า k ที่นำมาเปรียบเทียบ ไม่ได้แปลว่าค่า k ที่ดีที่สุดมีความหมายทางชีวภาพ

### กราฟจากโค้ด

**สัญญาณ EEG ตัวอย่าง**

![กราฟสัญญาณ EEG](figures/1_raw_signal.png)

**Elbow และ Silhouette**

![กราฟ Elbow และ Silhouette](figures/2_elbow.png)

**ผลการจัดกลุ่มบน PCA**

![กราฟ PCA แสดงกลุ่ม K-Means](figures/3_cluster_pca.png)

## ไฟล์ผลลัพธ์

- `results/cluster_assignments.csv`: หมายเลข epoch และ cluster
- `results/pca_embedding.csv`: พิกัด PCA ของแต่ละ epoch
- `results/bandpower_features.csv`: features ที่ใช้จัดกลุ่ม
- `results/metrics.json`: ขนาดข้อมูลและคะแนนประเมินของโมเดล
- `results/elbow_result.csv`: คะแนนเปรียบเทียบจำนวนคลัสเตอร์

## ชุดข้อมูลที่เกี่ยวข้องเพิ่มเติม

[EEG Emotion and Stress Recognition Dataset บน Kaggle](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) เป็นแหล่งข้อมูลเพิ่มเติมที่อาจใช้ศึกษาต่อด้านอารมณ์และความเครียด ลิงก์นี้ยังไม่ได้ใช้คำนวณผลในตารางข้างต้น ก่อนนำมาเข้า pipeline ต้องตรวจสอบรูปแบบไฟล์ ป้ายกำกับ sampling rate และเงื่อนไขการใช้งานของชุดข้อมูลนั้นก่อน

## ข้อจำกัด

- หมายเลขคลัสเตอร์เป็นเพียงรหัส ไม่ได้แทนสภาวะจิตใจหรือการวินิจฉัย
- Silhouette และ Davies-Bouldin วัดรูปทรง/การแยกของกลุ่มเท่านั้น
- ชุดข้อมูล Kaggle ที่ใช้หลักไม่มี label จึงไม่สามารถวัดความตรงกับอารมณ์หรือพฤติกรรมจริงได้
- ขั้นตอนกรองและคัด artifact เป็นค่าตั้งต้นเพื่อการศึกษา ไม่ใช่คำแนะนำทางคลินิก
## References

- Project Structure reference: 
<https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering>
- Sam Nikolas. *EEG Dataset*. Kaggle.  
<https://www.kaggle.com/datasets/samnikolas/eeg-dataset>
- DEAP: A Database for Emotion Analysis using Physiological Signals.  
<https://www.eecs.qmul.ac.uk/mmv/datasets/deap/>
