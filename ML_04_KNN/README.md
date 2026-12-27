# Lab 4: K-Nearest Neighbors (KNN) กับข้อมูลการใช้ไฟฟ้า

โครงงานนี้สาธิตการจำแนกระดับการใช้ไฟฟ้ารายวันด้วย K-Nearest Neighbors (KNN) โดยใช้ข้อมูลจาก [Kaggle: Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) ซึ่งอ้างอิงชุดข้อมูล UCI [Individual household electric power consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

> ข้อควรทราบ: ไฟล์ต้นฉบับมีค่าการใช้ไฟฟ้า แต่ไม่มีป้ายพฤติกรรมผู้ใช้ โครงงานจึงสร้างคลาส Low, Medium และ High จาก quantile ของข้อมูลช่วงฝึก ผลจำแนกอธิบายระดับการใช้ไฟฟ้าตามเกณฑ์นี้เท่านั้น ไม่ได้ยืนยันพฤติกรรมหรือเหตุผลการใช้ไฟฟ้าของบุคคล

## โครงสร้างโปรเจกต์

```text
ML_04_KNN/
├── _code/
│   ├── load_data.py       # โหลดและตรวจรูปแบบข้อมูล
│   ├── preprocess.py      # รวมข้อมูลรายวัน สร้างฟีเจอร์และคลาส
│   └── knn_model.py       # ฝึก KNN และเลือกพารามิเตอร์
├── _data/                 # วาง household_power_consumption.txt ที่นี่ (ไม่อัปโหลดข้อมูลดิบ)
├── _evaluation/
│   └── evaluate.py        # ประเมินโมเดลและบันทึกผล
├── _plot_result/          # กราฟ PNG ที่สร้างจากโค้ด
├── _result/               # ตาราง CSV, JSON และโมเดลที่ฝึกแล้ว
├── KNN_main.py            # จุดเริ่มรันทั้ง pipeline
├── requirements.txt
└── README.md
```

## ข้อมูลนำเข้าและการเตรียมข้อมูล

ข้อมูลต้นฉบับเป็นบันทึกกำลังไฟฟ้าระดับนาทีของครัวเรือนหนึ่ง มีคอลัมน์วันเวลาและการวัดไฟฟ้าหลายชนิด ใช้ `Global_active_power` ซึ่งมีหน่วยกิโลวัตต์เป็นตัวแปรหลัก สัญลักษณ์ `?` จะถูกแปลงเป็นค่าว่าง

1. อ่านไฟล์ข้อความคั่นด้วย `;` และรวม Date/Time เป็นดัชนีเวลา
2. คำนวณค่าเฉลี่ยกำลังไฟฟ้าต่อวัน และแปลงเป็นพลังงานโดยประมาณ kWh/วัน (ค่าเฉลี่ย kW × 24)
3. เก็บเฉพาะวันที่มีข้อมูลอย่างน้อย 95% ของจำนวนตัวอย่างที่คาดหวังต่อวัน
4. สร้างฟีเจอร์จากการใช้ไฟวันก่อนหน้า ค่าเฉลี่ยย้อนหลัง 7 วัน วันในสัปดาห์ เดือน และวันหยุดสุดสัปดาห์
5. แบ่งข้อมูลตามลำดับเวลา 60% train, 20% validation และ 20% test เพื่อไม่ให้ข้อมูลอนาคตรั่วไปสู่การฝึก
6. กำหนด Low/Medium/High ด้วย quantile 1/3 และ 2/3 ที่คำนวณจาก train เท่านั้น
7. ใช้ StandardScaler ภายใน pipeline ของ KNN โดย scaler เรียนรู้ค่าจากชุด train เท่านั้น

## กระบวนการเรียนรู้และประเมินผล

ฝึก KNN baseline ที่ `k=5` และทดลอง `k` หลายค่า (`3, 5, 7, 11, 15, 21`) กับ `weights` แบบ `uniform` และ `distance` เลือกพารามิเตอร์จาก Macro F1 บน validation แล้วประเมินครั้งสุดท้ายบน test เทียบกับ majority-class baseline

รายงาน Accuracy, Balanced Accuracy, Macro Precision, Macro Recall และ Macro F1 พร้อม confusion matrix แต่ละคลาสไม่มีข้อมูลป้ายกำกับจากผู้ใช้จริง จึงไม่ใช่การประเมินความถูกต้องของพฤติกรรม

## ผังงาน

```mermaid
flowchart TD
    A[ดาวน์โหลด / อ่านไฟล์ข้อมูลนาที] --> B[จัดการค่าว่างและเวลา]
    B --> C[สรุปกำลังไฟเป็น kWh รายวัน]
    C --> D[สร้างฟีเจอร์ย้อนหลังและปฏิทิน]
    D --> E[แบ่ง train / validation / test ตามเวลา]
    E --> F[สร้างคลาส Low / Medium / High จาก quantile ของ train]
    F --> G[ปรับสเกลและฝึก KNN หลายค่า k]
    G --> H[เลือกโมเดลด้วย Macro F1 บน validation]
    H --> I[ประเมินบน test และเทียบ majority baseline]
    I --> J[บันทึก CSV, JSON, โมเดล และกราฟ]
```

## ติดตั้งและใช้งาน

ต้องมี Python 3.10 ขึ้นไป เปิด terminal ที่โฟลเดอร์ `ML_04_KNN` แล้วรัน:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ดาวน์โหลด `household_power_consumption.txt` จาก [หน้า Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) และวางไว้ที่ `_data/household_power_consumption.txt` จากนั้นสั่งรัน pipeline:

```powershell
.\.venv\Scripts\python.exe KNN_main.py
```

ถ้าต้องการให้โปรแกรมดาวน์โหลดไฟล์จาก Kaggle โดยตรง ให้ตั้งค่า Kaggle CLI/token ก่อน แล้วใช้:

```powershell
.\.venv\Scripts\python.exe KNN_main.py --download
```

กราฟและตารางจะถูกสร้างใหม่จากข้อมูลและโค้ดเมื่อรัน ไม่ต้องสร้างภาพด้วยโปรแกรมวาดรูป

## ผลทดลองจากข้อมูลที่ใช้ใน Repository

ชุดทดลองใช้การแบ่งข้อมูลตามเวลา และเลือก `k=21`, `weights=uniform` จาก validation ตาม Macro F1 ผลบน test:

| โมเดล | Accuracy | Balanced Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.461 | 0.333 | 0.210 |
| KNN (k=5) | 0.590 | 0.579 | 0.575 |
| Tuned KNN (k=21) | 0.546 | 0.533 | 0.532 |

ในชุดทดสอบนี้ baseline KNN `k=5` ให้คะแนนสูงกว่าโมเดลที่เลือกจาก validation จึงควรรายงานผลทั้งสองค่า ไม่ควรสรุปว่าการจูนเพิ่มประสิทธิภาพเสมอ ผลนี้เป็นการทดลองกับอนุกรมเวลาของครัวเรือนเดียวและคลาสที่สร้างจาก quantile ไม่ใช่ข้อสรุปทั่วไปเกี่ยวกับผู้ใช้ไฟฟ้า

## กราฟที่สร้างจากโค้ด

### การใช้ไฟฟ้ารายวัน

![แนวโน้มการใช้ไฟฟ้ารายวัน](_plot_result/1_daily_consumption.png)

### จำนวนตัวอย่างแต่ละคลาส

![สัดส่วนคลาส train validation test](_plot_result/2_class_distribution.png)

### ผลการค้นหาค่า k

![การจูน KNN](_plot_result/3_knn_tuning.png)

### เปรียบเทียบโมเดล

![คะแนนโมเดลบน test](_plot_result/4_model_comparison.png)

### Confusion matrix ของ tuned KNN

![Confusion matrix](_plot_result/5_confusion_matrix.png)

## ไฟล์ผลลัพธ์

- `_result/daily_classification.csv` — การใช้ไฟรายวันและคลาสที่สร้าง
- `_result/metrics.csv` — ตัวชี้วัดของ baseline, KNN และ tuned KNN
- `_result/tuning_results.csv` — คะแนน validation ของค่าพารามิเตอร์ที่ทดลอง
- `_result/confusion_*.csv`, `_result/report_*.csv` — confusion matrix และรายงานแยกคลาส
- `_result/data_summary.json`, `_result/best_parameters.json` — สรุปข้อมูลและพารามิเตอร์ที่เลือก
- `_result/knn_model.joblib` — pipeline ของ tuned KNN

## เอกสารอ้างอิง

1. Kaggle. [Electric Power Consumption Data Set](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set).
2. Dua, D. and Graff, C. [UCI Machine Learning Repository: Individual household electric power consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). 2013.
3. scikit-learn. [KNeighborsClassifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html).
