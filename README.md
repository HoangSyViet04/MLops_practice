mlops-monthly-churn-batch/
├── configs/
│   └── params.yaml            # Tập trung đường dẫn, siêu tham số, ngưỡng drift
├── data/
│   ├── raw/                   # month_01_train, month_02_batch, month_03_drift
│   └── predictions/           # Kết quả chấm điểm từng tháng (.parquet)
├── src/
│   ├── generate_data.py       # Sinh dữ liệu giả lập 3 tháng
│   ├── validate.py            # Luật kiểm tra schema bằng Pandera
│   ├── train.py               # Huấn luyện Pipeline LightGBM + log lên MLflow
│   ├── predict.py             # Kéo model từ MLflow Registry để chấm điểm lô
│   └── monitor.py             # Chạy Evidently AI phát hiện Data Drift
├── dags/
│   └── monthly_churn_dag.py   # Luồng điều phối 4 bước của Apache Airflow
├── app/
│   ├── api.py                 # REST API bằng FastAPI + Pydantic
│   └── Dockerfile             # Đóng gói API thành container riêng
├── reports/                   # File báo cáo drift dạng HTML của từng tháng
├── tests/                     # Bộ test tự động bằng Pytest
├── .github/workflows/ci.yml   # Pipeline CI kiểm tra code & test khi push Git
├── docker-compose.yaml        # Dựng đồng bộ Airflow + Postgres + MLflow
└── requirements.txt           # Khóa phiên bản thư viện Python
