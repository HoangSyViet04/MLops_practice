# Kế Hoạch Học & Thực Hành Dự Án MLOps: Dự Đoán Khách Hàng Rời Bỏ (Monthly Churn)

> **Tư duy triển khai:** Làm cuốn chiếu từng giai đoạn (Phase 0 → Phase 5). Làm xong, kiểm tra chạy đúng mục tiêu của giai đoạn hiện tại rồi mới bước sang giai đoạn kế tiếp.

---

## 1. Dự án này mô phỏng bài toán thực tế nào?

Trong thực tế, một công ty dịch vụ (SaaS, viễn thông, ngân hàng…) có hàng chục nghìn khách hàng. Họ cần hai thứ:

1. **Chấm điểm định kỳ đầu mỗi tháng (Batch):** Lấy danh sách khách hàng tháng mới → kiểm tra dữ liệu có bị bẩn không → dự đoán xác suất rời bỏ của từng người → kiểm tra xem hành vi khách hàng tháng này có bị lệch so với lúc huấn luyện không → nếu lệch thì tự động gửi cảnh báo cần huấn luyện lại.
2. **Dự đoán tức thời (Real-time API):** Khi hệ thống chăm sóc khách hàng gửi thông tin của 1 khách hàng bất kỳ lên, dịch vụ trả về ngay xác suất khách đó sắp rời bỏ.

Dự án này giúp bạn tự tay dựng toàn bộ vòng đời đó từ con số 0.

---

## 2. Toàn cảnh hệ thống hoạt động ra sao?

```mermaid
flowchart LR
    A["1. Dữ liệu thô hàng tháng"] --> B["2. Kiểm tra dữ liệu sạch<br/>(Pandera)"]
    B -->|"Tháng 1 (có nhãn)"| C["3. Huấn luyện mô hình<br/>(LightGBM Pipeline)"]
    C --> D["4. Kho quản lý mô hình<br/>(MLflow Registry)"]
    C --> E["Lưu mốc chuẩn tháng 1<br/>(để so sánh độ lệch)"]

    B -->|"Tháng 2, 3 (chấm điểm)"| F["5. Tự động hóa hàng tháng<br/>(Airflow)"]
    D -->|"Lấy bản chính thức"| F
    F --> G["6. Kiểm tra độ lệch dữ liệu<br/>(Evidently AI)"]
    E --> G
    G -->|"Bình thường"| H["Hoàn tất"]
    G -->|"Bị lệch mạnh"| I["Cảnh báo huấn luyện lại"]

    D -->|"Lấy bản chính thức"| J["7. Dịch vụ API dự đoán nhanh<br/>(FastAPI)"]
```

---

## 3. Tổ chức dự án (Mỗi thư mục làm nhiệm vụ gì?)

| Thư mục / Tệp | Nhiệm vụ chính |
| :--- | :--- |
| `configs/` | Nơi tập trung mọi cấu hình (đường dẫn, tham số mô hình, ngưỡng cảnh báo) để không sửa rải rác trong code. |
| `data/` | Chứa dữ liệu giả lập 3 tháng, dữ liệu mốc chuẩn tháng 1 và kết quả dự đoán từng tháng (không đẩy lên Git). |
| `src/` | Toàn bộ mã nguồn xử lý chính: sinh dữ liệu, kiểm tra dữ liệu, huấn luyện, chấm điểm lô và theo dõi độ lệch. |
| `dags/` | Định nghĩa quy trình chạy tự động theo lịch hàng tháng của Airflow. |
| `app/` | Dịch vụ Web API nhận yêu cầu dự đoán tức thời và file đóng gói Docker riêng cho API. |
| `reports/` | Nơi lưu các báo cáo trực quan (trang web HTML) phân tích độ lệch dữ liệu từng tháng. |
| `tests/` | Bộ kiểm thử tự động để đảm bảo sửa code không làm hỏng tính năng cũ. |
| `.github/workflows/` | Cấu hình tự động chạy kiểm tra chất lượng code mỗi khi đẩy lên GitHub. |
| `docker-compose.yaml` | Bật đồng bộ toàn bộ hạ tầng (Cơ sở dữ liệu, MLflow, Airflow, API) chỉ bằng một lệnh. |

---

## 4. Năm điểm quan trọng cần thiết kế đúng ngay từ đầu

Đây là 5 vấn đề hay gặp khiến nhiều người làm nửa chừng phải sửa lại từ đầu. Ta giải quyết triệt để trong kế hoạch này:

1. **Tách riêng quy tắc kiểm tra lúc Học và lúc Dự đoán:** Dữ liệu tháng 1 (lúc học) có cột kết quả `churn`, còn tháng 2 và 3 (lúc dự đoán) thì không có. Bộ kiểm tra dữ liệu phải tách rõ 2 trường hợp này.
2. **Tạo sẵn "mốc chuẩn" từ tháng 1 để đo độ lệch:** Muốn biết xác suất dự đoán tháng mới có bị bất thường hay không, lúc huấn luyện xong phải lưu lại kết quả dự đoán trên tập kiểm thử (validation) của tháng 1 làm mốc đối chiếu.
3. **Không gắn cứng địa chỉ máy cục bộ vào code:** Khi chạy trên máy cá nhân địa chỉ là `localhost`, nhưng đưa vào Docker các dịch vụ gọi nhau bằng tên container. Mọi địa chỉ kết nối phải đọc qua cấu hình/biến môi trường và cho phép tải mô hình qua mạng thay vì đọc đường dẫn ổ cứng.
4. **Tách gọn thư viện cho từng vai trò:** Container của FastAPI chỉ cần thư viện tối thiểu để dự đoán cho nhẹ; container Airflow cần cài thêm thư viện ML và cấu hình chạy chế độ nhẹ để không ngốn RAM máy cá nhân.
5. **Kiểm thử tự động phải chạy độc lập:** Trên GitHub Actions sẽ không có sẵn dữ liệu thật hay máy chủ MLflow đang bật, nên bài test phải tự tạo dữ liệu giả nhỏ và giả lập mô hình để luôn chạy qua ổn định.

---

## 5. Lộ trình triển khai 6 Giai đoạn (11 Ngày)

### Phase 0: Dựng khung dự án & Tạo dữ liệu giả lập (Ngày 1)

- **Mục tiêu:** Có kho lưu trữ Git gọn gàng, môi trường Python sạch và bộ dữ liệu 3 tháng sát thực tế để dùng xuyên suốt dự án.
- **Việc cần làm:**
  1. Khởi tạo Git, tạo bộ khung thư mục và cấu hình loại trừ các file rác/dữ liệu nặng khỏi Git.
  2. Tạo môi trường Python 3.11 riêng biệt và cài nhóm thư viện cốt lõi.
  3. Viết chương trình tạo 3 bộ dữ liệu khách hàng:
     - **Tháng 1 (Huấn luyện):** Có nhãn rời bỏ thật theo quy luật (khách ít tương tác, nhiều khiếu nại dễ rời bỏ hơn) và có cài sẵn một tỷ lệ nhỏ dữ liệu bị thiếu hợp lệ (~3–5%).
     - **Tháng 2 (Bình thường):** Cùng đặc điểm phân phối như tháng 1, không có nhãn.
     - **Tháng 3 (Bị lệch dữ liệu):** Cố tình thay đổi mạnh chi tiêu, số khiếu nại và gói cước để sau này thử nghiệm hệ thống cảnh báo.
- **Bài học MLOps:** Cách tổ chức dự án chuẩn mực và tạo dữ liệu kiểm chứng có kiểm soát.
- **Kiểm tra đạt chuẩn:**
  - [ ] Sinh đủ 3 tệp dữ liệu tháng 1, 2, 3 trong `data/raw/`.
  - [ ] Đẩy bản commit đầu tiên sạch sẽ lên GitHub (không dính dữ liệu hay môi trường ảo).

---

### Phase 1: Chuẩn hóa quy trình ML & Chặn dữ liệu bẩn (Ngày 2–3)

- **Mục tiêu:** Thoát khỏi kiểu code rời rạc trên Notebook; đảm bảo dữ liệu đầu vào sai sẽ bị chặn ngay lập tức và cách xử lý lúc học giống hệt lúc dự đoán.
- **Việc cần làm:**
  1. Đưa toàn bộ đường dẫn, siêu tham số và ngưỡng phân loại ra tệp cấu hình chung.
  2. Xây dựng bộ luật kiểm tra dữ liệu tự động: đủ cột, đúng kiểu dữ liệu, mã khách hàng không trùng, chi tiêu không âm, gói cước hợp lệ, tỷ lệ thiếu dữ liệu dưới 15%.
  3. Gộp toàn bộ bước làm sạch (điền giá trị thiếu, mã hóa danh mục) và mô hình LightGBM vào **một đường ống duy nhất (Pipeline)** để không bao giờ bị lệch công thức giữa lúc học và lúc dự đoán.
  4. Lưu lại bộ mốc chuẩn của tháng 1 (kèm xác suất dự đoán trên tập kiểm thử) để dùng ở Phase 3.
  5. Viết chương trình chấm điểm lô: bắt buộc qua bước kiểm tra dữ liệu trước khi dự đoán và lưu kết quả.
- **Bài học MLOps:** Chống lệch dữ liệu huấn luyện – phục vụ (Training-Serving Skew) và kiểm soát chất lượng dữ liệu đầu vào (Data Validation).
- **Kiểm tra đạt chuẩn:**
  - [ ] Huấn luyện xong mô hình đạt độ chính xác tốt và chấm điểm thành công tệp tháng 2.
  - [ ] Cố tình làm hỏng dữ liệu (đổi tên 1 cột hoặc cho chi tiêu bị âm) → chương trình lập tức dừng lại và báo rõ cột nào bị lỗi.

---

### Phase 2: Quản lý thí nghiệm & Kho phiên bản mô hình với MLflow (Ngày 4–5)

- **Mục tiêu:** Xóa bỏ thói quen lưu tay hàng loạt file `model_v1`, `model_final`; theo dõi tập trung mọi lần thử nghiệm và đổi phiên bản mô hình mà không cần sửa code dự đoán.
- **Việc cần làm:**
  1. Khởi chạy máy chủ MLflow trên máy cá nhân (bật chế độ phân phối file mô hình qua mạng).
  2. Tích hợp MLflow vào bước huấn luyện để tự động lưu lại: tham số đã dùng, các chỉ số đánh giá (ROC-AUC, PR-AUC, F1), biểu đồ ma trận nhầm lẫn và bản mô hình hoàn chỉnh.
  3. Chạy thử 4–5 thí nghiệm khác nhau (ví dụ so sánh Logistic Regression cơ bản với nhiều cấu hình LightGBM).
  4. Chọn mô hình tốt nhất đưa vào Kho mô hình (Model Registry) và gắn nhãn bản đang chạy chính thức (`@champion`).
  5. Chỉnh chương trình chấm điểm lô chuyển sang tự động lấy bản `@champion` từ MLflow thay vì đọc file cứng trên máy.
- **Bài học MLOps:** Quản lý thí nghiệm (Experiment Tracking) và tách rời việc chọn phiên bản mô hình khỏi mã nguồn vận hành (Model Registry).
- **Kiểm tra đạt chuẩn:**
  - [ ] Mở giao diện web MLflow so sánh được trực quan các lần chạy.
  - [ ] Đổi nhãn `@champion` sang một phiên bản mô hình khác trên giao diện web → chạy lại bước dự đoán thấy hệ thống tự dùng bản mới mà không cần sửa dòng code nào.

---

### Phase 3: Giám sát chất lượng & Phát hiện lệch dữ liệu (Ngày 6)

- **Mục tiêu:** Biết chính xác khi nào dữ liệu ngoài thực tế đã thay đổi quá nhiều so với lúc huấn luyện để kịp thời báo động.
- **Việc cần làm:**
  1. Xây dựng chương trình giám sát dùng Evidently AI, lấy bộ mốc chuẩn tháng 1 đối chiếu với dữ liệu và kết quả dự đoán của tháng mới.
  2. Kiểm tra đồng thời 2 loại lệch:
     - **Lệch dữ liệu đầu vào (Data Drift):** Đặc điểm khách hàng có thay đổi bất thường không?
     - **Lệch kết quả dự đoán (Prediction Drift):** Phân phối xác suất rời bỏ đầu ra có thay đổi bất thường không?
  3. Xuất cùng lúc 2 đầu ra: một trang báo cáo HTML trực quan để con người đọc, và một cờ trạng thái Đúng/Sai (`is_drifted`) bật cảnh báo khi tỷ lệ cột bị lệch vượt quá 30%.
- **Bài học MLOps:** Giám sát mô hình sau triển khai (Model Monitoring) — biết khi nào mô hình bắt đầu "lỗi thời" dù chưa có nhãn thực tế của tháng mới.
- **Kiểm tra đạt chuẩn:**
  - [ ] Chạy kiểm tra tháng 2 → báo trạng thái bình thường, báo cáo xanh.
  - [ ] Chạy kiểm tra tháng 3 → bật cờ cảnh báo lệch dữ liệu và mở file HTML thấy rõ biểu đồ báo đỏ ở đúng các cột đã làm lệch.

---

### Phase 4: Tự động hóa chu kỳ hàng tháng bằng Airflow & Docker (Ngày 7–9)

- **Mục tiêu:** Biến các bước chạy tay rời rạc thành một dây chuyền tự động hoàn toàn trong Docker: có lịch chạy, tự thử lại khi gặp sự cố và tự rẽ nhánh cảnh báo.
- **Việc cần làm:**
  1. Đóng gói môi trường Airflow có sẵn thư viện ML cần thiết.
  2. Dựng đồng bộ toàn bộ hạ tầng trong một mạng Docker chung gồm: Cơ sở dữ liệu Postgres (dùng chung cho Airflow & MLflow), máy chủ MLflow và cụm Airflow chế độ gọn nhẹ.
  3. Huấn luyện lại một lần để đẩy mô hình `@champion` vào MLflow trong Docker.
  4. Thiết kế quy trình tự động (DAG) gồm 4 bước nối tiếp nhau:
     1. Kiểm tra dữ liệu đầu vào.
     2. Tải mô hình `@champion` chấm điểm toàn bộ khách hàng.
     3. Chạy giám sát độ lệch và xuất báo cáo HTML.
     4. Rẽ nhánh thông minh: nếu ổn thì ghi nhận hoàn tất; nếu lệch mạnh thì chuyển sang nhánh phát cảnh báo cần huấn luyện lại (ghi log hoặc gửi tin nhắn Webhook).
  5. Đặt lịch tự chạy vào sáng mùng 1 hàng tháng, bật tự thử lại 2 lần nếu lỗi, và cho phép truyền tên tệp tháng 2 hoặc tháng 3 khi bấm chạy thử thủ công.
- **Bài học MLOps:** Điều phối quy trình tự động (Workflow Orchestration) và đóng gói hạ tầng tái lập được (Containerization).
- **Kiểm tra đạt chuẩn:**
  - [ ] Mở giao diện Airflow, chạy thử với dữ liệu tháng 2 → quy trình chạy xanh và đi vào nhánh hoàn tất bình thường.
  - [ ] Chạy thử với dữ liệu tháng 3 → quy trình tự động rẽ sang nhánh cảnh báo huấn luyện lại và sinh đủ báo cáo HTML.

---

### Phase 5: Mở rộng Real-time API & Kiểm thử tự động CI (Ngày 10–11)

- **Mục tiêu:** Phục vụ dự đoán tức thời cho các hệ thống khác qua REST API và thiết lập lưới an toàn tự động kiểm tra chất lượng mỗi khi cập nhật code.
- **Việc cần làm:**
  1. Xây dựng dịch vụ Web API với FastAPI gồm 2 chức năng: kiểm tra tình trạng sống của dịch vụ (`/health`) và nhận thông tin 1 khách hàng trả về xác suất rời bỏ (`/predict`). Mô hình được tải sẵn một lần lúc khởi động để phản hồi nhanh.
  2. Đóng gói API thành container Docker gọn nhẹ và nối chung vào hệ thống.
  3. Viết bộ kiểm thử tự động cho 3 phần trọng yếu: kiểm tra luật dữ liệu bẩn, kiểm tra đầu ra mô hình luôn hợp lệ (xác suất từ 0 đến 1), và kiểm tra API hoạt động đúng (dùng mô hình giả lập để không phụ thuộc máy chủ ngoài).
  4. Thiết lập GitHub Actions tự động kiểm tra quy chuẩn viết code và chạy toàn bộ bộ kiểm thử mỗi khi đẩy code lên GitHub.
- **Bài học MLOps:** Phục vụ mô hình thời gian thực (Model Serving) và tích hợp liên tục (CI cho dự án ML).
- **Kiểm tra đạt chuẩn:**
  - [ ] Gọi thử API chạy trong Docker qua giao diện Swagger UI trả về xác suất chính xác.
  - [ ] Đẩy code lên GitHub thấy dấu tích xanh chạy vượt qua toàn bộ ở mục Actions.

---

## 6. Bảng Theo Dõi Tiến Độ (11 Ngày)

| Giai đoạn | Trọng tâm | Thời gian dự kiến | Trạng thái |
| :--- | :--- | :---: | :---: |
| **Phase 0** | Khung dự án, môi trường & dữ liệu 3 tháng | Ngày 1 | ⬜ Chưa làm |
| **Phase 1** | Cấu hình, Pandera & Sklearn Pipeline | Ngày 2 – 3 | ⬜ Chưa làm |
| **Phase 2** | MLflow Tracking & Model Registry (`@champion`) | Ngày 4 – 5 | ⬜ Chưa làm |
| **Phase 3** | Giám sát Data Drift & Prediction Drift | Ngày 6 | ⬜ Chưa làm |
| **Phase 4** | Tự động hóa với Airflow & Docker Compose | Ngày 7 – 9 | ⬜ Chưa làm |
| **Phase 5** | FastAPI Docker, Pytest & GitHub Actions CI | Ngày 10 – 11 | ⬜ Chưa làm |

---

## 7. Gợi ý nâng cấp sau khi hoàn thành (Tùy chọn)

Nếu muốn dự án ấn tượng hơn nữa sau khi xong Phase 5:
- **Tự động huấn luyện lại (Auto-Retraining):** Khi nhánh cảnh báo lệch dữ liệu kích hoạt, tự động gọi một luồng huấn luyện mới, so sánh điểm với bản `@champion` hiện tại và chỉ thay thế nếu bản mới tốt hơn.
- **Kho lưu trữ chuẩn Cloud (MinIO):** Giả lập AWS S3 trên máy cá nhân để lưu file mô hình và báo cáo thay vì lưu trên thư mục máy tính.
