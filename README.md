# Monthly Customer Churn Prediction — End-to-End MLOps

Dự án thực hành xây dựng hệ thống **MLOps hoàn chỉnh (End-to-End)** cho bài toán **dự đoán khách hàng rời bỏ dịch vụ (Customer Churn)** theo chu kỳ hàng tháng.

---

## 1. Bài toán & Mục tiêu

Trong thực tế, các doanh nghiệp cung cấp dịch vụ định kỳ (SaaS, viễn thông, tài chính…) cần phát hiện sớm nhóm khách hàng có nguy cơ rời bỏ để kịp thời chăm sóc và giữ chân. Một mô hình học máy chạy trong sản phẩm thực tế cần giải quyết đồng thời các bài toán vận hành:

- **Ngăn dữ liệu bẩn & lệch công thức xử lý:** Chặn dữ liệu sai kiểu, thiếu cột, giá trị âm trước khi đưa vào mô hình; đảm bảo bước tiền xử lý lúc huấn luyện và lúc dự đoán đồng nhất tuyệt đối.
- **Quản lý thí nghiệm & phiên bản mô hình:** Theo dõi chỉ số các lần thử nghiệm và tách rời việc chọn phiên bản chạy thật (`@champion`) khỏi mã nguồn dự đoán.
- **Giám sát sau triển khai (Model Monitoring):** Đầu tháng mới chưa có nhãn rời bỏ thực tế — hệ thống phải tự đối chiếu phân phối dữ liệu & xác suất dự đoán với mốc chuẩn để phát hiện sớm **Data Drift** và **Prediction Drift**.
- **Tự động hóa theo lịch:** Điều phối toàn bộ chu kỳ kiểm tra → chấm điểm → giám sát → rẽ nhánh cảnh báo tự động hàng tháng trên Docker.
- **Phục vụ song song Batch & Real-time:** Hỗ trợ vừa chấm điểm theo lô hàng tháng (Airflow), vừa dự đoán tức thời từng khách hàng qua REST API (FastAPI).

---

## 2. Luồng hoạt động của hệ thống

```mermaid
flowchart LR
    RAW["Dữ liệu thô hàng tháng<br/>(Parquet)"] --> VAL["1. Kiểm chuẩn dữ liệu<br/>(Pandera)"]
    VAL -->|"Tháng 1 (Huấn luyện)"| TRN["2. Huấn luyện Pipeline<br/>(LightGBM + Sklearn)"]
    TRN -->|"Log metrics, artifacts"| MLF["3. MLflow Tracking &<br/>Model Registry (@champion)"]
    TRN -->|"Lưu mốc chuẩn"| REF["Reference Tháng 1"]

    VAL -->|"Tháng mới (Batch)"| DAG["4. Apache Airflow DAG<br/>(Chạy mùng 1 hàng tháng)"]
    MLF -->|"@champion"| DAG
    DAG --> PRED["Kết quả dự đoán (.parquet)"]
    PRED --> MON["5. Giám sát Drift<br/>(Evidently AI)"]
    REF --> MON
    MON -->|"Bình thường"| OK["Hoàn tất chu kỳ"]
    MON -->|"Lệch > 30% cột / Prediction Drift"| ALERT["Cảnh báo huấn luyện lại"]
```

---

## 3. Công nghệ sử dụng

| Nhóm chức năng | Công cụ |
| :--- | :--- |
| **Xử lý & Mô hình ML** | Python 3.11, Pandas, PyArrow, Scikit-learn (`Pipeline`, `ColumnTransformer`), LightGBM |
| **Kiểm chuẩn dữ liệu** | Pandera (tách riêng `train` & `inference` schema, kiểm tra tỷ lệ Null < 15%) |
| **Quản lý thí nghiệm & Model** | MLflow Tracking & Model Registry (alias `@champion`), Postgres backend |
| **Giám sát Drift** | Evidently AI (Data Drift + Prediction Drift, xuất báo cáo HTML) |
| **Điều phối & Hạ tầng** | Apache Airflow (`LocalExecutor`, TaskFlow API), Docker & Docker Compose, PostgreSQL |
| **Serving & CI/CD** | FastAPI, Pydantic, Pytest, Ruff, GitHub Actions *(Phase 5)* |

---

## 4. Hướng dẫn chạy nhanh

### Cách 1: Chạy cụm dịch vụ bằng Docker Compose (MLflow + Airflow + Postgres)

```powershell
# 1. Khởi chạy toàn bộ hạ tầng (Postgres, MLflow cổng 5000, Airflow cổng 8080)
docker compose up -d --build

# 2. Sinh dữ liệu giả lập 3 tháng (chạy với venv local)
python -m src.generate_data

# 3. Huấn luyện và đẩy mô hình lên MLflow Docker (sau đó gắn alias @champion trên http://localhost:5000)
python -m src.train --model-type lgbm --n-estimators 200 --learning-rate 0.05 --max-depth 5 --run-name lgbm_docker_champion
```

Truy cập giao diện quản lý:

- **MLflow UI:** `http://localhost:5000`
- **Airflow UI:** `http://localhost:8080` (tài khoản mặc định: `airflow` / `airflow`) → bật và Trigger DAG `monthly_churn_batch_pipeline` cho dữ liệu Tháng 2 (`month_02_batch.parquet`) hoặc Tháng 3 (`month_03_drift.parquet`).

### Cách 2: Chạy các module lẻ ở môi trường Python local

```powershell
python -m src.generate_data                                         # Sinh dữ liệu 3 tháng
python -m src.validate --input data/raw/month_02_batch.parquet      # Kiểm tra schema đầu vào
python -m src.predict                                               # Chấm điểm lô từ @champion
python -m src.monitor                                               # Kiểm tra Drift & xuất HTML
```

---

## 5. Lộ trình triển khai

- [x] **Phase 0:** Khởi tạo môi trường Python 3.11 & sinh dữ liệu giả lập 3 tháng (ổn định & drift)
- [x] **Phase 1:** Chuẩn hóa cấu hình, luật kiểm tra Pandera & đóng gói Sklearn Pipeline
- [x] **Phase 2:** Quản lý thí nghiệm, Confusion Matrix & Model Registry (`@champion`) với MLflow
- [x] **Phase 3:** Giám sát Data Drift & Prediction Drift bằng Evidently AI
- [x] **Phase 4:** Điều phối luồng Batch tự động theo lịch bằng Apache Airflow & Docker Compose
- [x] **Phase 5:** Đóng gói FastAPI Real-time Serving, bộ test Pytest & GitHub Actions CI
