# ML-03-Classification
# การจำแนกการใช้ไฟฟ้าในครัวเรือนด้วย Decision Tree

โครงงานนี้ใช้ Decision Tree จำแนกระดับกำลังไฟฟ้าเฉลี่ยของ **ชั่วโมงถัดไป** เป็น Low, Medium และ High จากประวัติการใช้ไฟฟ้าและเวลา เพื่อศึกษารูปแบบการใช้ไฟฟ้าของครัวเรือน

ข้อมูลมาจาก [Household Electric Power Consumption บน Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) และ [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) ซึ่งเก็บข้อมูลบ้านหนึ่งหลังในฝรั่งเศสทุก 1 นาที ระหว่างเดือนธันวาคม 2006 ถึงพฤศจิกายน 2010 มี 2,075,259 แถว

ระดับ Low, Medium และ High สร้างจากค่ากำลังไฟฟ้าในชุดฝึก จึงใช้ศึกษาระดับการใช้ไฟฟ้าได้ ส่วนกิจกรรมของผู้ใช้งาน เช่น การทำอาหารหรือการอยู่บ้าน ต้องมีข้อมูลกำกับเพิ่มเติม

## ผังงาน

```mermaid
flowchart TD
    A[ดาวน์โหลดไฟล์ UCI จาก Kaggle] --> B[อ่านวัน เวลา และค่าทางไฟฟ้า]
    B --> C[รวมข้อมูลเป็นรายชั่วโมงและคัดชั่วโมงที่ข้อมูลไม่ครบ]
    C --> D[สร้างข้อมูลย้อนหลังและคุณลักษณะเวลา]
    D --> E[กำหนดเป้าหมายเป็นกำลังไฟฟ้าชั่วโมงถัดไป]
    E --> F[แบ่งชุดฝึกและชุดทดสอบตามเวลา]
    F --> G[สร้างคลาสจากเกณฑ์ที่คำนวณด้วยชุดฝึก]
    G --> H[ฝึก Decision Tree และปรับพารามิเตอร์]
    H --> I[ประเมินบนชุดทดสอบ]
    I --> J[บันทึกคะแนน ตาราง และกราฟ]
```

## โครงสร้างไฟล์

```text
ML-03-Classification/
├── data_/                  # วางไฟล์ household_power_consumption.txt
├── model/                  # โมเดลที่สร้างจากการรัน
├── result_csv/             # ตารางสรุป คะแนน และผลทำนาย
├── result_plot/            # กราฟจากโค้ด
├── load_data.py            # อ่านข้อมูลและสรุปค่าว่าง
├── plot_data.py            # วาดกราฟสำรวจข้อมูล
├── preprocess.py           # เตรียมคุณลักษณะ คลาส และแบ่งเวลา
├── decision_tree.py        # ฝึกต้นไม้พื้นฐาน
├── fine_tune.py            # เลือกพารามิเตอร์ด้วย TimeSeriesSplit
├── dt_test.py              # ประเมินและเปรียบเทียบโมเดล
├── run_proj.py             # รันทุกขั้นตอน
├── requirements.txt
└── README.md
```

## ข้อมูลนำเข้าและการเตรียมข้อมูล

- ไฟล์ต้นฉบับคั่นคอลัมน์ด้วย `;` มี `Date`, `Time`, `Global_active_power`, `Global_reactive_power`, `Voltage`, `Global_intensity` และ `Sub_metering_1` ถึง `Sub_metering_3`
- ค่ากำลังไฟฟ้าแสดงเป็น kW ส่วน sub-metering ในข้อมูลรายนาทีแสดงเป็น Wh
- รวมค่าราย 1 นาทีเป็นค่าเฉลี่ยรายชั่วโมง ชั่วโมงที่มีค่า active power น้อยกว่า 45 นาทีจะถูกตัดออกจากการสร้างตัวอย่าง
- ใช้กำลังไฟฟ้าชั่วโมงปัจจุบันและย้อนหลัง 3 ชั่วโมง รวมถึงค่า reactive power, voltage และ sub-metering ในชั่วโมงปัจจุบัน ประกอบกับชั่วโมง วันในสัปดาห์ เดือน และวันหยุดสุดสัปดาห์ของชั่วโมงเป้าหมาย
- ตั้งเป้าหมายเป็น `Global_active_power` ของชั่วโมงถัดไป แบ่งข้อมูลตามเวลาเป็นชุดฝึกประมาณ 80% และชุดทดสอบประมาณ 20% โดยเว้นตัวอย่างฝึกที่มีเป้าหมายตรงกับจุดเริ่มชุดทดสอบ
- ใช้ quantile ที่ 33.3% และ 66.7% ของเป้าหมายในชุดฝึกเพื่อกำหนด Low, Medium และ High แล้วใช้เกณฑ์เดียวกันกับชุดทดสอบ

## การเรียนรู้และการประเมิน

โมเดลพื้นฐานใช้ `DecisionTreeClassifier` ด้วยค่าเริ่มต้นและ `random_state=42` จากนั้น `fine_tune.py` ทดลอง criterion, max depth และ min samples per leaf รวม 18 ชุดพารามิเตอร์ ใช้ `TimeSeriesSplit` 3 รอบและเลือกจาก Macro F1 ของชุดตรวจสอบ

ประเมินทั้งสองโมเดลบนช่วงเวลาที่กันไว้ด้วย Accuracy, Balanced Accuracy, Precision, Recall และ F1 แบบ macro พร้อม confusion matrix และกราฟเปรียบเทียบ

## ติดตั้งและใช้งาน

เปิด PowerShell ในโฟลเดอร์ `ML-03-Classification` แล้วรัน

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) หรือ [ไฟล์ต้นฉบับ UCI](https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip) แตก ZIP แล้ววางไฟล์ไว้ที่ `data_/household_power_consumption.txt`

```powershell
.\.venv\Scripts\python.exe run_proj.py
```

โปรแกรมสร้างโมเดลใน `model/` ตารางใน `result_csv/` และภาพกราฟใน `result_plot/` สามารถรันสคริปต์แต่ละขั้นได้ตามลำดับในผังงาน หากเวอร์ชันไลบรารีต่างจากรอบทดลอง ให้รันเพื่อสร้างโมเดลใหม่

## ผลการทดลอง

การทดลองนี้ใช้ข้อมูลต้นฉบับ UCI จำนวน 2,075,259 แถว พบค่าว่างของค่าทางไฟฟ้า 25,979 แถว หลังรวมรายชั่วโมง สร้างคุณลักษณะ และแบ่งตามเวลา ได้ชุดฝึก 27,271 ตัวอย่าง และชุดทดสอบ 6,819 ตัวอย่าง เกณฑ์จากชุดฝึกอยู่ที่ประมาณ 0.3949 และ 1.3945 kW

| โมเดล | Accuracy | Balanced Accuracy | Macro F1 | Depth | Leaves |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.5951 | 0.6053 | 0.6032 | 36 | 5,272 |
| Tuned | 0.6667 | 0.6803 | 0.6740 | 8 | 173 |

พารามิเตอร์ที่เลือกคือ `criterion=entropy`, `max_depth=8` และ `min_samples_leaf=50` โดยได้ Macro F1 เฉลี่ยในการตรวจสอบตามเวลา 0.7018 โมเดลที่ปรับพารามิเตอร์ทำคะแนนบนชุดทดสอบได้สูงขึ้นในรอบทดลองนี้

ดู [ตารางเปรียบเทียบ](result_csv/06_compare_models.csv) และ [กราฟเปรียบเทียบ](result_plot/06_compare_models.png) ผลรายคลาสอยู่ใน `result_csv/06_report_*.csv`

## ตัวอย่างกราฟจากโค้ด

กราฟต่อไปนี้สร้างจากข้อมูล UCI ในรอบทดลองนี้ด้วย Matplotlib รัน `python run_proj.py` เพื่อสร้างใหม่

### รูปแบบการใช้ไฟฟ้าตามชั่วโมง

กราฟค่าเฉลี่ยกำลังไฟฟ้าแต่ละชั่วโมงจาก `plot_data.py`

![กำลังไฟฟ้าเฉลี่ยตามชั่วโมง](result_plot/02_hour_profile.png)

### เปรียบเทียบคะแนนรายคลาส

กราฟจาก `dt_test.py` แสดงคะแนนรวมและ Precision, Recall, F1 ของ Low, Medium และ High บนชุดทดสอบตามเวลา

![คะแนนรวมและรายคลาสของ Baseline และ Tuned](result_plot/06_class_metrics.png)

### Confusion Matrix ของโมเดล Tuned

แถวแสดงคลาสจริง คอลัมน์แสดงคลาสที่โมเดลทำนาย

![Confusion Matrix ของโมเดล Tuned](result_plot/06_confusion_tuned.png)

### ผลการเลือกพารามิเตอร์

กราฟจาก `fine_tune.py` แสดงชุดพารามิเตอร์ที่ได้คะแนน Macro F1 เฉลี่ยสูงสุดในการตรวจสอบตามเวลา

![คะแนนพารามิเตอร์จากการตรวจสอบตามเวลา](result_plot/05_top_params.png)

## ข้อจำกัดและแหล่งอ้างอิง

ผลนี้มาจากบ้านหนึ่งหลังในช่วงเวลาที่ระบุ การนำไปใช้กับครัวเรือนอื่นควรประเมินเพิ่มเติม ความสำคัญของคุณลักษณะสะท้อนการแบ่งข้อมูลของต้นไม้และไม่ยืนยันเหตุของพฤติกรรม

- [UCI: Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54)
- [Kaggle: Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
- [Scikit-learn: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [ตัวอย่างโครงสร้างห้องเรียน](https://github.com/aproot-en/Machine-Learning/tree/main/ML-03-Classification)
