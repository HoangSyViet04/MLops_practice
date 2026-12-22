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

## 2. Pandera & Sklearn Pipeline (`src/validate.py`, `src/train.py`)

- **Pandera (Data Validation):** Đóng vai trò "bảo vệ cổng". Kiểm tra đủ tên cột, đúng kiểu dữ liệu, không âm, giá trị danh mục hợp lệ, tỷ lệ Null `< 15%`.
  - Tách 2 schema: `train` (có cột nhãn `churn`) và `inference` (không có `churn`).
  - Dùng `lazy=True` để gom và báo **tất cả các cột lỗi** trong 1 lần chạy.
- **Training-Serving Skew (Lệch giữa lúc học và lúc phục vụ):**
  - Nếu điền giá trị thiếu (`SimpleImputer`) hoặc mã hóa chữ (`OneHotEncoder`) rời ở ngoài rồi mới train, lúc dự đoán rất dễ viết nhầm công thức.
  - **Cách giải quyết:** Nhét tất cả bước xử lý + `LGBMClassifier` vào **1 `sklearn.pipeline.Pipeline` duy nhất**. Lúc dự đoán chỉ cần ném DataFrame thô vào `pipeline.predict_proba(df)`.

---

## 3. MLflow (`Tracking` & `Model Registry`)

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
  - Dùng `mlflow.sklearn.load_model()` (thay vì `pyfunc`) để gọi được `.predict_proba()`.

---

## 4. Evidently AI (`src/monitor.py`)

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

## 5. Docker & Docker Compose (`docker/`, `docker-compose.yaml`)

- **Image vs Container:**
  - `Dockerfile`: Bản công thức cài môi trường (Python + thư viện).
  - **Image:** Bản cài đặt được đúc ra từ `Dockerfile` (nằm yên trên ổ đĩa).
  - **Container:** Phần mềm đang chạy từ Image đó (cô lập giống máy ảo nhưng siêu nhẹ vì dùng chung nhân OS).
- **Docker Compose:** Dựng đồng bộ nhiều container (`postgres`, `mlflow`, `airflow`, `api`) vào chung 1 mạng ảo `mlops-net`:
  - Trong mạng Docker, các container gọi nhau bằng **tên dịch vụ** (`http://mlflow:5000`, `postgres:5432`), **không dùng `localhost`**.
  - **Bind mount (`./dags:/opt/airflow/dags`):** Nối thẳng thư mục Windows vào container → sửa file DAG hoặc `src/` trên máy là Airflow tự nhận luôn, không cần build lại.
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

## 6. Apache Airflow (`dags/monthly_churn_dag.py`)

- **Các thành phần bên trong Airflow:**
  - **DAG (`.py` trong `dags/`):** Sơ đồ các bước chạy nối tiếp theo 1 chiều (`validate` → `predict` → `monitor` → `branch`). Nguyên tắc: **Thin DAG, Fat `src/`** (DAG chỉ nối bước, logic nằm trong `src/`).
  - **Scheduler:** Bộ não canh lịch (`schedule="0 8 1 * *"` = 8h sáng mùng 1 hàng tháng), quét `dags/` và quyết định lúc nào chạy task.
  - **Executor (`LocalExecutor`) & Worker:** Nhận lệnh từ Scheduler để giao cho Worker thực thi từng task.
  - **Metadata DB (Postgres):** Lưu trạng thái `success / failed / skipped` của từng task. Executor nhìn vào đây để biết được chạy bước tiếp theo hay `retries=2`.
  - **Webserver (`:8080`):** Giao diện web đọc Metadata DB lên cho người xem và bấm Trigger thủ công.
- **3 khái niệm hay dùng trong DAG:**
  - `catchup=False`: Không chạy bù lại cho các tháng trong quá khứ tính từ `start_date`.
  - **XCom:** Cách các task truyền dữ liệu cho nhau — **chỉ truyền đường dẫn file hoặc dict nhỏ**, tuyệt đối không truyền cả DataFrame.
  - **`@task.branch`:** Ngã rẽ điều kiện — trả về đúng tên hàm của nhánh muốn đi tiếp, nhánh còn lại tự động thành `skipped` (màu hồng).

---

## 7. FastAPI, Pytest, Ruff & CI/CD

- **FastAPI (`app/api.py`):**
  - Dùng **Pydantic** kiểm tra JSON đầu vào (sai kiểu/số âm tự chặn trả lỗi `422`).
  - Dùng **`lifespan`** load model `@champion` **1 lần duy nhất lúc bật server** và giữ trong `app.state.model` trên RAM.
  - Nếu mất kết nối MLflow lúc khởi động, `/health` trả `503` (không sập ngang).
- **Ruff (`ruff check .`):** Công cụ quét lỗi code tĩnh (import thừa, biến chưa dùng, chuẩn PEP8). Dùng `ruff check . --fix` để tự sửa các lỗi an toàn.
- **Pytest (`pytest -v`):** Tự quét các file `tests/test_*.py` và hàm `test_*`.
  - **Nguyên tắc viết test cho CI:** Test phải chạy **độc lập** (tự tạo DataFrame giả nhỏ, dùng mock model cho FastAPI `TestClient`) để chạy được trên máy ảo GitHub mà không cần bật MLflow/Docker.
- **CI vs CD (`.github/workflows/ci.yml`):**
  - **CI (Continuous Integration):** Mỗi khi `push` hoặc mở Pull Request, GitHub tạo máy ảo Ubuntu chạy `ruff` + `pytest`. Pass hết mới hiện dấu tích xanh để bảo vệ nhánh `master`/`main` (CI **không** tự merge).
  - **CD (Continuous Delivery/Deployment):** Bước nối tiếp khi có server Cloud/Docker Hub — CI xanh xong sẽ tự động build Docker image đẩy lên Registry và deploy bản mới ra server chạy thật (hoặc tự reload/retrain model khi có Drift).
