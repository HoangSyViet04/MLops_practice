"""
FILE: dags/monthly_churn_dag.py - Luồng điều phối tự động hàng tháng bằng Apache Airflow

1. MỤC TIÊU:
   Tự động hóa toàn bộ quy trình chấm điểm Churn và giám sát độ lệch dữ liệu (Data Drift)
   vào sáng mùng 1 hàng tháng mà không cần người bấm chạy tay từng file Python.

2. TẠI SAO CẦN NÓ:
   - Có lịch chạy định kỳ (schedule) và tự thử lại 2 lần (retries=2) nếu mạng/DB chập chờn.
   - Tự động rẽ nhánh thông minh: dữ liệu bình thường thì kết thúc êm đẹp; dữ liệu bị lệch
     mạnh thì rẽ sang nhánh cảnh báo cần huấn luyện lại mô hình.

3. LUỒNG HOẠT ĐỘNG (4 BƯỚC):
   [validate_input_data] -> [run_batch_inference] -> [evaluate_data_drift] -> [branch_drift_alert]
                                                                                  ├── False -> [log_completed]
                                                                                  └── True  -> [alert_retrain_needed]
"""

from datetime import datetime, timedelta
from pathlib import Path
import logging
import pandas as pd

from airflow.decorators import dag, task
from airflow.models.param import Param

from src.config import load_config
from src.monitor import run_monitoring
from src.predict import run_predict
from src.validate import validate_dataframe

logger = logging.getLogger(__name__)

# Cấu hình mặc định cho các task trong DAG
DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": 2,                         # Tự chạy lại tối đa 2 lần nếu task bị lỗi tạm thời
    "retry_delay": timedelta(minutes=2),  # Đợi 2 phút giữa mỗi lần thử lại
}


@dag(
    dag_id="monthly_churn_batch_pipeline",
    description="Kiểm tra dữ liệu -> Chấm điểm @champion -> Giám sát Drift -> Rẽ nhánh cảnh báo",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 1, 1),
    schedule="0 8 1 * *",                 # Tự động chạy lúc 08:00 sáng ngày mùng 1 hàng tháng
    catchup=False,                        # Không chạy bù các tháng trong quá khứ
    tags=["mlops", "churn", "batch"],
    # Khai báo tham số động để lúc bấm 'Trigger DAG w/ config' có thể chọn Tháng 2 hoặc Tháng 3
    params={
        "input_file": Param("data/raw/month_02_batch.parquet", type="string"),
        "month_label": Param("month_02", type="string"),
    },
)
def monthly_churn_dag():
    @task
    def validate_input_data(input_file: str) -> str:
        """Bước 1: Kiểm tra schema và chất lượng dữ liệu đầu vào bằng Pandera."""
        df = pd.read_parquet(input_file)
        validate_dataframe(df, mode="inference")
        logger.info("Dữ liệu %s đạt chuẩn Pandera (%d dòng).", input_file, len(df))
        return input_file               # Chỉ truyền đường dẫn (chuỗi nhỏ) qua XCom, không truyền DataFrame

    @task
    def run_batch_inference(validated_file: str, month_label: str) -> str:
        """Bước 2: Tải model @champion từ MLflow và chấm điểm toàn bộ khách hàng."""
        output_file = f"data/predictions/preds_{month_label}.parquet"
        result_path = run_predict(validated_file, output_file)
        return str(result_path)

    @task
    def evaluate_data_drift(prediction_file: str, month_label: str) -> dict:
        """Bước 3: Chạy Evidently đối chiếu với mốc chuẩn Tháng 1 và xuất báo cáo HTML."""
        cfg = load_config()
        report_output = f"reports/drift_{month_label}.html"
        summary = run_monitoring(
            reference_path=cfg["data"]["reference_path"],
            current_path=prediction_file,
            report_output=report_output,
        )
        return summary

    @task.branch
    def branch_drift_alert(drift_summary: dict) -> str:
        """Bước 4: Đọc cờ is_drifted để quyết định rẽ sang nhánh nào (trả về đúng tên hàm task)."""
        if drift_summary["is_drifted"]:
            return "alert_retrain_needed"
        return "log_completed"

    @task
    def log_completed(drift_summary: dict) -> None:
        """Nhánh bình thường: Ghi nhận chu kỳ tháng hoàn tất an toàn."""
        logger.info(
            "Hoàn tất batch tháng mới! Không có drift (tỷ lệ cột lệch: %.0f%%). Báo cáo: %s",
            drift_summary["share_of_drifted_features"] * 100,
            drift_summary["report_path"],
        )

    @task
    def alert_retrain_needed(drift_summary: dict) -> None:
        """Nhánh cảnh báo: Phát hiện drift mạnh -> cảnh báo cần huấn luyện lại mô hình."""
        logger.warning(
            "CANH BAO DATA DRIFT! Các cột bị lệch: %s (tỷ lệ %.0f%%). "
            "Prediction drift=%s. Xem báo cáo tại: %s",
            drift_summary["drifted_features"],
            drift_summary["share_of_drifted_features"] * 100,
            drift_summary["prediction_drifted"],
            drift_summary["report_path"],
        )

    # Nối thứ tự chạy của 4 bước
    validated = validate_input_data("{{ params.input_file }}")
    predicted = run_batch_inference(validated, "{{ params.month_label }}")
    drift_result = evaluate_data_drift(predicted, "{{ params.month_label }}")
    branch = branch_drift_alert(drift_result)

    # Gắn 2 nhánh đích vào sau cổng rẽ nhánh
    branch >> [log_completed(drift_result), alert_retrain_needed(drift_result)]


# Khởi tạo DAG để Airflow Scheduler quét thấy
monthly_churn_dag()