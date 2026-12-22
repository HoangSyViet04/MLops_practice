# Sổ Tay Kiến Thức MLOps (Đọc Nhanh Để Nhớ Lại)

> Tài liệu tóm tắt toàn bộ kiến thức cốt lõi đã thực hành trong dự án **Monthly Churn Prediction**. Lâu ngày quên, chỉ cần đọc lại file này 3 phút là nhớ toàn bộ luồng.

---

## 1. Bức tranh tổng thể: MLOps khác gì train model trên Notebook?

Trên Notebook, bạn chỉ chạy tay 1 lần ra file `.pkl` rồi thôi. Trong thực tế (MLOps), hệ thống phải tự sống và chạy bền vững qua nhiều tháng:

1. **Chặn dữ liệu bẩn** trước khi đưa vào model (**Pandera**).
2. **Đóng gói tiền xử lý + model** chung 1 đường ống để lúc học và lúc dự đoán không lệch công thức (**Sklearn Pipeline**).
3. **Quản lý thí nghiệm & đổi phiên bản model không cần sửa code** (**MLflow Registry `@champion`**).
4. **Tự phát hiện khi dữ liệu thực tế thay đổi** dù chưa có nhãn thật (**Evidently AI**).
5. **Tự động chạy định kỳ hàng tháng** có thử lại khi lỗi và rẽ nhánh cảnh báo (**Airflow**).
6. **Phục vụ dự đoán tức thời** (**FastAPI**) + **Đóng gói chạy mọi nơi** (**Docker**) + **Kiểm tra tự động mỗi lần đẩy code** (**Pytest + Ruff + GitHub Actions CI**).

---

## 2. Luồng Hoạt Động Thực Tế Từng Kịch Bản (Ai gọi ai? Chạy ra sao?)

```mermaid
flowchart LR
    TRN["train.py<br/>(Huấn luyện)"] -->|"(1) Lưu model + metrics"| MLF["MLflow (:5000)"]
    MLF <-->|"Metadata/Alias"| PG["Postgres (:5432)"]
    MLF <-->|"File model.pkl"| ART["mlartifacts/"]
    AIR["Airflow (:8080)<br/>(Chấm điểm lô hàng tháng)"] -->|"(2) Kéo @champion"| MLF
    API["FastAPI (:8000)<br/>(Dự đoán tức thời)"] -->|"(3) Kéo @champion 1 lần vào RAM"| MLF
```

Đọc phần này theo kiểu kể chuyện từng bước để hình dung ngay hệ thống ngoài đời chạy thế nào:

### Luồng A: Lúc Huấn Luyện & Chọn Bản Model Chính Thức (`train.py` → MLflow)

1. Bạn chạy `python -m src.train ...` (thử nhiều thuật toán/siêu tham số khác nhau).
2. `train.py` đọc file dữ liệu Tháng 1 → đẩy qua **Pandera (`validate.py`)** kiểm tra đủ cột, đúng kiểu, không âm, có cột `churn`. Nếu sai là dừng ngay tại chỗ.
3. Dữ liệu sạch đi vào **1 `Pipeline` duy nhất** (`SimpleImputer` điền thiếu → `OneHotEncoder` mã hóa chữ → `LightGBM` học).
4. `train.py` chấm điểm tập kiểm thử (`X_val`) ra `roc_auc`, `pr_auc`, `f1_score`, vẽ ảnh Confusion Matrix, **lưu lại `reference_month_01.parquet`** (kèm cột xác suất `churn_proba` để làm mốc cho Evidently sau này).
5. `train.py` gửi toàn bộ thông số & gói model (`model.pkl`, `MLmodel` *(file hướng dẫn cách giải nén model)*, `Signature` *(bản khai báo tên/kiểu cột đầu vào–ra)*) qua mạng lên **MLflow Server (`:5000`)**:
   - MLflow ghi chữ/số (metrics, params, version) vào **Postgres**.
   - MLflow lưu file nặng (`model.pkl`, ảnh) vào thư mục **`mlartifacts/`**.
6. Bạn mở web MLflow (`localhost:5000`) so sánh các lần chạy → chọn bản ngon nhất đăng ký tên `churn_batch_model` → gắn nhãn **`@champion`** (nhãn này được lưu trong Postgres).

---

### Luồng B: Chu Kỳ Chấm Điểm Tự Động Hàng Tháng (Airflow Batch Pipeline)

*Kịch bản: Sáng 8h ngày mùng 1 hàng tháng (hoặc lúc bạn bấm Trigger trên web Airflow):*

1. File `dags/monthly_churn_dag.py` khai báo sẵn thứ tự 4 bước và `catchup=False` (không chạy bù quá khứ).
2. **`airflow-scheduler`** canh đúng lịch → đọc `monthly_churn_dag.py` → tạo một lượt chạy mới.
3. **`Executor` (`LocalExecutor`)** nhận từng task và giao cho **`Worker`** chạy lần lượt theo thứ tự:
   - **Task 1 (`validate_input_data`):** Worker đọc file tháng mới → gọi Pandera kiểm tra → ổn thì trả về **đường dẫn file** (lưu vào XCom, không nhét cả bảng dữ liệu nặng vào XCom).
   - **Task 2 (`run_batch_inference`):** Worker gọi sang **`http://mlflow:5000`** xin `models:/churn_batch_model@champion` → MLflow tra Postgres lấy đúng `model.pkl` gửi qua mạng về cho Worker nạp lên RAM → Worker chấm điểm toàn bộ khách hàng → xuất file `preds_month_XX.parquet` → trả đường dẫn file về XCom.
   - **Task 3 (`evaluate_data_drift`):** Worker gọi `src/monitor.py` → lấy `reference_month_01.parquet` so với `preds_month_XX.parquet` bằng **Evidently AI** → xuất báo cáo `drift_month_XX.html` + trả về dict nhỏ có cờ `is_drifted` (`True/False`).
   - **Task 4 (`branch_drift_alert` - `@task.branch`):** Kiểm tra `is_drifted`:
     - Nếu `False` (bình thường như Tháng 2) → chạy `log_completed`, bỏ qua (`skipped`) nhánh cảnh báo.
     - Nếu `True` (lệch > 30% cột như Tháng 3) → chạy `alert_retrain_needed` báo động cần train lại, bỏ qua (`skipped`) nhánh `log_completed`.
4. Mỗi bước chạy xong (`success` / `failed` / `skipped`), Worker ghi trạng thái về **Metadata DB (Postgres)** → `Scheduler/Executor` nhìn vào DB để biết được chạy bước tiếp theo hay thử lại (`retries=2`).
5. **`airflow-webserver` (`:8080`)** chỉ là cái màn hình đọc Metadata DB lên để bạn nhìn sơ đồ xanh/hồng và đọc log.

---

### Luồng C: Dự Đoán Tức Thời Cho 1 Khách Hàng (`FastAPI` Real-time)

1. **Lúc container `api` mới bật lên (`lifespan` — *hàm chạy 1 lần lúc bật/tắt server*):**
   - `app/api.py` gọi sang **`http://mlflow:5000`** xin `models:/churn_batch_model@champion`.
   - MLflow vào Postgres tra xem `@champion` là Version mấy và file nằm ở đâu trong `mlartifacts/` → gửi bộ file qua HTTP về thư mục tạm (`/tmp/...`) của `api` → giải nén `model.pkl` nạp thẳng vào **RAM (`app.state.model`)** → dọn thư mục tạm.
   - *(Nếu lúc khởi động mà MLflow đang tắt: `api` vẫn sống nhưng `app.state.model = None` → ai gọi `/health` hoặc `/predict` đều nhận lỗi `503 Service Unavailable — server chưa sẵn sàng`).*
2. **Khi ứng dụng/nhân viên gửi `POST /predict` kèm JSON 1 khách hàng:**
   - **Pydantic** kiểm tra JSON đầu vào ngay lập tức: nếu `monthly_spend` âm hoặc `plan_type` lạ → chặn trả về lỗi **`422 Unprocessable Entity` (dữ liệu gửi lên sai quy tắc)** ngay, không chạm tới model.
   - Nếu JSON hợp lệ → chuyển thành DataFrame 1 dòng → gọi thẳng `app.state.model.predict_proba()` đang nằm sẵn trên **RAM** (không cần hỏi lại MLflow nữa, mất vài mili-giây) → trả JSON xác suất & nhãn `0/1`:

   ```json
   // Gửi lên (Request):
   {"tenure_months": 12, "monthly_spend": 65.5, "support_tickets": 3, "days_since_last_active": 20, "plan_type": "basic"}
   // Nhận về (Response):
   {"churn_probability": 0.6142, "churn_prediction": 1, "threshold": 0.5, "model_uri": "models:/churn_batch_model@champion"}
   ```

---

### Luồng D: Đẩy Code Lên GitHub & Kiểm Tra Tự Động (CI)

1. Bạn sửa code ở máy → chạy `ruff check .` và `pytest -v` (chạy độc lập bằng **mock model** *(model giả lập trả số cố định)* & dữ liệu giả nhỏ, không cần bật Docker/MLflow).
2. Bạn `git push` lên nhánh `master` (hoặc mở *Pull Request* — yêu cầu gộp nhánh) → GitHub tự đọc file `.github/workflows/ci.yml`.
3. GitHub mượn 1 máy ảo **Ubuntu** sạch tinh → kéo code về → cài Python 3.11 + thư viện → chạy `ruff check .` và `pytest -v`.
4. Nếu mọi bài test đều pass → hiện **dấu tích xanh ✅** (nếu mở PR, người duyệt thấy xanh mới bấm Merge; CI không tự động merge). Nếu lỗi → báo đỏ ❌ và gửi mail/cảnh báo ngay.

---

### Luồng E: Cách Các Container Docker Phối Hợp Với Nhau (`docker-compose.yaml`)

1. `docker compose up -d` bật mạng ảo chung `mlops-net`.
2. **`postgres`** chạy đầu tiên và tự chạy `init-dbs.sql` tạo 2 DB riêng (`airflow` và `mlflow`). Khi **`healthcheck`** *(bài kiểm tra tự động của Docker xem Postgres đã khởi động xong và nhận kết nối được chưa)* báo `healthy` thì các dịch vụ khác mới được phép chạy theo.
3. **`mlflow`**, **`airflow-*`**, **`api`** cùng nằm trong mạng `mlops-net` nên gọi nhau bằng **tên dịch vụ** (`http://mlflow:5000`, `postgres:5432`), còn bạn ngồi trên trình duyệt Windows thì gọi vào cổng đã mở ra ngoài (`localhost:5000`, `localhost:8080`, `localhost:8000`).

---

## 3. Tóm Tắt Nhanh Từng Công Cụ (Tra Cứu Ngắn)

### 3.1 Pandera & Sklearn Pipeline (`src/validate.py`, `src/train.py`)

- **Pandera (Data Validation):** Đóng vai trò "bảo vệ cổng". Kiểm tra đủ tên cột, đúng kiểu dữ liệu, không âm, giá trị danh mục hợp lệ, tỷ lệ Null `< 15%`.
  - Tách 2 schema: `train` (có cột nhãn `churn`) và `inference` (không có `churn`).
  - Dùng `lazy=True` để gom và báo **tất cả các cột lỗi** trong 1 lần chạy.
- **Training-Serving Skew (Lệch giữa lúc học và lúc phục vụ):**
  - Nếu điền giá trị thiếu (`SimpleImputer`) hoặc mã hóa chữ (`OneHotEncoder`) rời ở ngoài rồi mới train, lúc dự đoán rất dễ viết nhầm công thức.
  - **Cách giải quyết:** Nhét tất cả bước xử lý + `LGBMClassifier` vào **1 `sklearn.pipeline.Pipeline` duy nhất**. Lúc dự đoán chỉ cần ném DataFrame thô vào `pipeline.predict_proba(df)`.

---

### 3.2 MLflow (`Tracking` & `Model Registry`)

- **Tracking Server:** Lưu lịch sử mọi lần chạy thử (`Experiments` → `Runs`): tham số, điểm (`roc_auc`, `pr_auc`, `f1_score`), biểu đồ Confusion Matrix và file model kèm `Signature`.
- **Tách 2 nơi lưu trữ:**
  - **Backend Store (Postgres):** Lưu chữ/số nhẹ (tên run, metrics, version, alias, đường dẫn trỏ tới model).
  - **Artifact Store (`./mlartifacts`):** Lưu file nặng (`model.pkl`, ảnh PNG).
- **Model Registry & Alias (`@champion`):**
  - Đưa các bản tốt nhất vào tab `Models` thành `Version 1`, `Version 2`…
  - Gắn nhãn `@champion` cho bản đang chạy chính thức. Code `predict.py` và `api.py` chỉ gọi đúng 1 địa chỉ `models:/churn_batch_model@champion`.
  - **Tác dụng:** Muốn nâng cấp hoặc quay lui phiên bản model, chỉ cần dời nhãn `@champion` trên web MLflow — **không cần sửa dòng code nào**.
- **Cơ chế tải model qua mạng (`--serve-artifacts`):**
  - FastAPI/Airflow gọi HTTP tới MLflow → MLflow tra Postgres tìm đúng thư mục trong `mlartifacts` → gửi file về thư mục tạm (`/tmp/...`) → giải nén nạp lên **RAM** → tự dọn thư mục tạm.
  - Dùng `mlflow.sklearn.load_model()` thay vì `mlflow.pyfunc.load_model()` *(cách load tổng quát của MLflow, nhưng mặc định hàm `.predict()` chỉ trả về nhãn `0/1`)* để giữ nguyên pipeline Sklearn và gọi được `.predict_proba()`.

---

### 3.3 Evidently AI (`src/monitor.py`)

- **Giải quyết bài toán gì?** Đầu tháng mới khi vừa chấm điểm xong, ta **chưa có nhãn thật** (chưa biết khách có bỏ đi thật không). Evidently giúp phát hiện sớm dấu hiệu mô hình bắt đầu lỗi thời.
- **Phân biệt 3 loại Drift (hay hỏi khi phỏng vấn):**
  1. **Data Drift:** Phân phối dữ liệu đầu vào tháng mới bị lệch so với mốc chuẩn (VD: chi tiêu tăng vọt, số khiếu nại gấp 3). → *Đo được ngay không cần nhãn.*
  2. **Prediction Drift:** Phân phối xác suất đầu ra (`churn_proba`) thay đổi bất thường. → *Đo được ngay không cần nhãn.*
  3. **Concept Drift:** Quy luật giữa đầu vào và đầu ra thay đổi (VD: trước đây 3 khiếu nại là churn, nay vẫn ở lại). → *Phải đợi cuối tháng có nhãn thật mới đo được.*
- **Mốc chuẩn `reference_month_01.parquet`:** Phải lưu từ tập **validation** (không dùng tập train để tránh bias) và **đã chấm sẵn `churn_proba`**, đồng thời **bỏ cột `customer_id`** (nếu giữ ID thì tháng nào cũng báo drift 100%).
- **Cách đọc nhanh báo cáo HTML của Evidently:**
  - `reference` (màu xanh lá) = Tháng 1; `current` (màu hồng/đỏ) = Tháng mới đang kiểm tra.
  - Bảng mini tự co giãn trục X theo từng tập, nên muốn nhìn độ lệch thật trên cùng trục số thì bấm mở rộng từng cột (`>`).

---

### 3.4 Docker & Docker Compose (`docker/`, `docker-compose.yaml`)

- **Image vs Container:**
  - `Dockerfile`: Bản công thức cài môi trường (Python + thư viện).
  - **Image:** Bản cài đặt được đúc ra từ `Dockerfile` (nằm yên trên ổ đĩa).
  - **Container:** Phần mềm đang chạy từ Image đó (cô lập giống máy ảo nhưng siêu nhẹ vì dùng chung nhân OS).
- **Docker Compose:** Dựng đồng bộ nhiều container (`postgres`, `mlflow`, `airflow`, `api`) vào chung 1 mạng ảo `mlops-net`:
  - Trong mạng Docker, các container gọi nhau bằng **tên dịch vụ** (`http://mlflow:5000`, `postgres:5432`), **không dùng `localhost`**.
  - **Bind mount (`./dags:/opt/airflow/dags`):** Nối thẳng thư mục trên máy Windows vào container → sửa file DAG hoặc `src/` trên máy là Airflow tự nhận luôn, không cần build lại.
  - **Volume (`postgres-db-volume`):** Kho lưu trữ riêng do Docker tự quản lý để giữ dữ liệu Postgres bền vững ngay cả khi tắt/xóa container.
- **Các lệnh Docker nhớ nhanh:**

  ```powershell
  docker compose up -d --build        # Build image (nếu cần) và bật chạy ngầm
  docker compose up -d postgres mlflow api   # Chỉ bật những dịch vụ cần thiết
  docker compose ps                   # Xem container của dự án đang chạy
  docker compose logs -f mlflow       # Xem log trực tiếp (Ctrl+C để thoát)
  docker compose stop                 # Tạm dừng container
  docker compose down                 # Tắt & xóa container (VẪN GIỮ dữ liệu DB trong volume)
  # CẢNH BÁO: Không dùng `docker compose down -v` vì `-v` sẽ xóa sạch database Postgres!
  ```

- *(Lưu ý Windows: Dùng `C:\Users\<User>\.wslconfig` để giới hạn RAM của `Vmmem`, tránh Docker ăn hết RAM máy).*

---

### 3.5 Apache Airflow (`dags/monthly_churn_dag.py`)

- **Các thành phần bên trong Airflow:**
  - **DAG (`.py` trong `dags/`):** Sơ đồ các bước chạy nối tiếp theo 1 chiều (`validate` → `predict` → `monitor` → `branch`). Nguyên tắc: **Thin DAG, Fat `src/`** (DAG chỉ nối bước, logic nằm trong `src/`).
  - **Scheduler:** Bộ não canh lịch (`schedule="0 8 1 * *"` = 8h sáng mùng 1 hàng tháng), quét `dags/` và quyết định lúc nào chạy task.
  - **Executor (`LocalExecutor`) & Worker:** Nhận lệnh từ Scheduler để giao cho Worker thực thi từng task.
  - **Metadata DB (Postgres):** Lưu trạng thái `success / failed / skipped` của từng task. Executor nhìn vào đây để biết được chạy bước tiếp theo hay `retries=2`.
  - **Webserver (`:8080`):** Giao diện web đọc Metadata DB lên cho người xem và bấm Trigger thủ công.
- **3 khái niệm hay dùng trong DAG:**
  - `catchup=False`: Không chạy bù lại cho các tháng trong quá khứ tính từ `start_date`.
  - **XCom:** Cách các task truyền tin cho nhau (chỉ cần `return` đường dẫn file trong hàm task). Vì XCom lưu trực tiếp trong DB Postgres nên **chỉ truyền đường dẫn hoặc dict nhỏ**, tuyệt đối không truyền cả DataFrame lớn kẻo làm chậm hoặc treo DB.
  - **`@task.branch`:** Ngã rẽ điều kiện — trả về đúng tên hàm của nhánh muốn đi tiếp, nhánh còn lại tự động thành `skipped` (màu hồng).

---

### 3.6 FastAPI, Pytest, Ruff & CI/CD

- **FastAPI (`app/api.py`):**
  - Dùng **Pydantic** kiểm tra JSON đầu vào (sai kiểu/số âm tự chặn trả lỗi `422`).
  - Dùng **`lifespan`** load model `@champion` **1 lần duy nhất lúc bật server** và giữ trong `app.state.model` trên RAM.
  - Nếu mất kết nối MLflow lúc khởi động, `/health` trả `503` (không sập ngang).
- **Ruff (`ruff check .`):** Công cụ quét lỗi code tĩnh (import thừa, biến chưa dùng, chuẩn PEP8). Dùng `ruff check . --fix` để tự sửa các lỗi an toàn.
- **Pytest (`pytest -v`):** Tự quét các file `tests/test_*.py` và hàm `test_*`.
  - **Nguyên tắc viết test cho CI:** Test phải chạy **độc lập** (tự tạo DataFrame giả nhỏ, dùng **mock model** *(model giả lập trả số cố định)* và **`TestClient`** *(công cụ của FastAPI giả lập gọi HTTP mà không cần bật server thật)*) để chạy được trên máy ảo GitHub mà không cần bật MLflow/Docker.
- **CI vs CD (`.github/workflows/ci.yml`):**
  - **CI (Continuous Integration):** Mỗi khi `push` hoặc mở Pull Request, GitHub tạo máy ảo Ubuntu chạy `ruff` + `pytest`. Pass hết mới hiện dấu tích xanh để bảo vệ nhánh `master`/`main` (CI **không** tự merge).
  - **CD (Continuous Delivery/Deployment):** Bước nối tiếp khi có server Cloud/Docker Hub — CI xanh xong sẽ tự động build Docker image đẩy lên Registry và deploy bản mới ra server chạy thật (hoặc tự reload/retrain model khi có Drift).
