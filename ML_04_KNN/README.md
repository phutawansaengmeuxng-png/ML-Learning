# Lab 4: จำแนกระดับการใช้ไฟฟ้าด้วย KNN

โปรเจกต์นี้ใช้ข้อมูลการใช้ไฟรายวันช่วง **6 เมษายน 2024–13 มิถุนายน 2025** จากมิเตอร์ของบ้านหนึ่งหลังในเวียนนา ประเทศออสเตรีย ข้อมูลมี 434 วัน และบันทึกหน่วย kWh ต่อวัน แหล่งชุดข้อมูลระบุว่าได้มาจาก Wiener Netze smart meter portal และเผยแพร่ภายใต้ Apache-2.0 ([Dataset](https://huggingface.co/datasets/francisrafal/single-home-electricity))

> คลาส Low, Medium, High ถูกสร้างจาก quantile ของค่าใช้ไฟในชุด train เพราะข้อมูลไม่มีป้ายพฤติกรรมผู้ใช้ ผลจึงบอกความสามารถในการจำแนกระดับใช้ไฟตามเกณฑ์ที่กำหนด ไม่ใช่การยืนยันพฤติกรรมจริง

## Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset download | [Single-home electricity dataset](https://huggingface.co/datasets/francisrafal/single-home-electricity) |
| Data source | Smart meter portal readings from one household in Vienna, Austria |
| Date range | 2024-04-06 to 2025-06-13 |
| Input file | `_data/single_home_electricity.csv` (downloaded by the run command; not committed) |
| Input columns | `Datum` (date), `Consumption_kWh` (daily use) |
| Dataset size | 434 daily records; 0 missing calendar days |
| Features | Previous day use, previous 7-day mean, weekday and month calendar features |
| Classes | Low / Medium / High, based on 1/3 and 2/3 quantiles of training data |
| Data split | Chronological: 60% train, 20% validation, 20% test (test has 86 days) |
| Model | StandardScaler + KNN; baseline k=5, tuned k selected from validation |
| Evaluation | Accuracy, macro precision, macro recall, macro F1, and confusion matrix |
| Score range | Tables, CSV files and charts use scores from 0 to 1 |

## โครงสร้างไฟล์

```text
ML_04_KNN/
├── _code/                 # โหลดข้อมูล เตรียมฟีเจอร์ และฝึก KNN
├── _data/                 # CSV ดิบ (ไม่นำขึ้น GitHub)
├── _evaluation/           # คะแนน รายงาน confusion matrix และตารางสรุป
├── _plot_result/          # กราฟ PNG ที่สร้างด้วย Python
├── _result/               # การจำแนกรายวันและโมเดลที่ฝึกแล้ว
├── KNN_main.py
├── requirements.txt
└── README.md
```

## วิธีทำงาน

1. อ่าน CSV ที่มี `Datum` (วันที่) และ `Consumption_kWh` (พลังงานรายวัน)
2. เติมวันที่ปฏิทินที่ขาด และสร้างฟีเจอร์ง่าย ๆ: ค่าใช้ไฟวันก่อนหน้า, ค่าเฉลี่ย 7 วันย้อนหลัง, วันในสัปดาห์ และเดือน
3. แบ่งข้อมูลตามเวลาเป็น train 60%, validation 20%, test 20%
4. ใช้ quantile ของ train แบ่งค่าใช้ไฟเป็น Low/Medium/High
5. ฝึก KNN โดยลองค่า k หลายค่า เลือกจาก Macro F1 บน validation แล้วรายงานผลบน test

## ติดตั้งและรัน

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe KNN_main.py --download
```

คำสั่ง `--download` ดาวน์โหลด CSV จากแหล่งชุดข้อมูลมาไว้ที่ `_data/single_home_electricity.csv` โปรแกรมจะสร้างตารางประเมินผลและกราฟใหม่ทุกครั้งที่รัน

## Classification Performance

ทุกแถวประเมินบนช่วง test เดียวกัน 86 วัน ค่า Precision, Recall และ F1 เป็น macro average คะแนนอยู่ในช่วง 0–1:

| KNN experiment | Selected K | Accuracy | Precision | Recall | F1 (macro) | Baseline accuracy | Baseline F1 (macro) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KNN baseline | 5 | 0.5000 | 0.4833 | 0.4492 | 0.4412 | 0.3837 | 0.1849 |
| Tuned KNN | 21 | 0.5349 | 0.5189 | 0.5028 | 0.5050 | 0.3837 | 0.1849 |

KNN ที่จูนแล้วทำคะแนนดีกว่า baseline ในช่วง test นี้ แต่เป็นข้อมูลบ้านเดียวและมีตัวอย่างไม่มาก จึงใช้เป็นการทดลองประกอบการเรียน ไม่ควรสรุปแทนบ้านหรือผู้ใช้ไฟทั่วไป

## กราฟจากโค้ด

![การใช้ไฟรายวัน](_plot_result/1_daily_consumption.png)

![จำนวนวันในแต่ละคลาส](_plot_result/2_class_distribution.png)

![เปรียบเทียบคะแนนโมเดล](_plot_result/3_model_comparison.png)

## ตารางประเมินผล

โฟลเดอร์ `_evaluation` มีไฟล์ที่เปิดดูเป็น CSV ได้:

- `metrics.csv` — คะแนนโมเดลแต่ละตัว
- `tuning_results.csv` — คะแนน validation ของค่า k และ weights ที่ลอง
- `data_quality.csv` — ช่วงวันที่ จำนวนแถว และวันที่ขาด
- `data_splits.csv` — วันเริ่ม/สิ้นสุดและจำนวนตัวอย่างของแต่ละชุด
- `class_distribution.csv` — จำนวน Low/Medium/High แยกตามชุดข้อมูล
- `confusion_*.csv` และ `report_*.csv` — ตารางจำแนกถูก/ผิดและคะแนนรายคลาส
- `experiment_summary.csv` — ค่า k ที่เลือกและผล test สรุป

อ้างอิงชุดข้อมูล: [Single-home electricity dataset](https://huggingface.co/datasets/francisrafal/single-home-electricity). ดาวน์โหลดข้อมูลดิบแยกต่างหากและไม่เก็บ CSV ต้นฉบับไว้ใน GitHub

