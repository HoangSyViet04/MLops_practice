"""
FILE: src/monitor.py - Giám sát chất lượng dữ liệu & mô hình (Model Monitoring)

1. MỤC TIÊU:
   So sánh dữ liệu tháng mới (Current) với tập mốc chuẩn tháng 1 (Reference) để xem:
   - Data Drift: Hành vi/đặc điểm khách hàng đầu vào có bị lệch phân phối không?
   - Prediction Drift: Phân phối xác suất dự đoán rời bỏ (churn_proba) có bất thường không?

2. TẠI SAO CẦN NÓ:
   Tại thời điểm đầu tháng khi mới chạy dự đoán, ta CHƯA CÓ nhãn thật (khách chưa bỏ đi).
   Nếu đợi cuối tháng mới biết mô hình đoán sai thì công ty đã mất khách.
   Monitor giúp phát hiện sớm dấu hiệu mô hình bắt đầu "lỗi thời" dựa trên độ lệch phân phối.

3. LUỒNG HOẠT ĐỘNG:
   [Reference Tháng 1 + Current Tháng mới]
       -> Chạy Evidently (DataDriftPreset + ColumnDriftMetric cho churn_proba)
       -> Xuất 2 đầu ra:
          (a) File HTML trực quan trong reports/ để con người xem biểu đồ.
          (b) Biến boolean `is_drifted` (True nếu >30% cột bị drift hoặc churn_proba drift)
              để Airflow tự động rẽ nhánh gửi cảnh báo huấn luyện lại.
"""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import ColumnDriftMetric
from evidently.report import Report

from src.config import load_config


def run_monitoring(
    reference_path: str | Path,
    current_path: str | Path,
    report_output: str | Path,
) -> dict[str, Any]:
    cfg = load_config()
    numeric_features = cfg["features"]["numeric"]
    categorical_features = cfg["features"]["categorical"]
    feature_cols = numeric_features + categorical_features
    drift_threshold = cfg["monitoring"]["drift_share_threshold"]

    monitor_cols = feature_cols + ["churn_proba"]
    ref_df = pd.read_parquet(reference_path)[monitor_cols]
    cur_df = pd.read_parquet(current_path)[monitor_cols]

    report = Report(
        metrics=[
            DataDriftPreset(columns=feature_cols, drift_share=drift_threshold),
            ColumnDriftMetric(column_name="churn_proba"),
        ]
    )
    report.run(reference_data=ref_df, current_data=cur_df)

    report_file = Path(report_output)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(report_file))

    result_dict = report.as_dict()
    drifted_features: list[str] = []
    prediction_drifted = False

    for metric in result_dict["metrics"]:
        res = metric.get("result", {})
        if "drift_by_columns" in res:
            for col in feature_cols:
                if res["drift_by_columns"].get(col, {}).get("drift_detected", False):
                    drifted_features.append(col)
        if res.get("column_name") == "churn_proba":
            prediction_drifted = bool(res.get("drift_detected", False))

    share_drifted = len(drifted_features) / len(feature_cols)
    data_drifted = share_drifted > drift_threshold
    is_drifted = data_drifted or prediction_drifted

    summary = {
        "is_drifted": is_drifted,
        "data_drifted": data_drifted,
        "prediction_drifted": prediction_drifted,
        "share_of_drifted_features": round(share_drifted, 4),
        "drifted_features": drifted_features,
        "report_path": str(report_file),
    }

    status_label = "CANH BAO: CO DRIFT!" if is_drifted else "BINH THUONG (KHONG DRIFT)"
    print(
        "\n=== BAO CAO GIAM SAT DRIFT (EVIDENTLY) ===\n"
        f"  Trang thai         : {status_label}\n"
        f"  is_drifted         : {is_drifted}\n"
        f"  Ty le cot bi drift : {share_drifted:.0%} ({len(drifted_features)}/{len(feature_cols)} cot)\n"
        f"  Cac cot bi drift   : {drifted_features or 'Khong co'}\n"
        f"  Prediction drift   : {prediction_drifted}\n"
        f"  Bao cao HTML       : {report_file}\n"
        "===========================================\n"
    )
    return summary


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Kiểm tra Data Drift & Prediction Drift bằng Evidently")
    parser.add_argument("--reference", default=cfg["data"]["reference_path"])
    parser.add_argument("--current", default="data/predictions/preds_month_02.parquet")
    parser.add_argument("--report-output", default="reports/drift_month_02.html")
    args = parser.parse_args()

    run_monitoring(args.reference, args.current, args.report_output)


if __name__ == "__main__":
    main()