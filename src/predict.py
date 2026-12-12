import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import load_config
from src.validate import validate_dataframe


def run_predict(input_path: str | Path, output_path: str | Path) -> Path:
    cfg = load_config()
    feature_cols = cfg["features"]["numeric"] + cfg["features"]["categorical"]
    threshold = cfg["model"]["prediction_threshold"]

    tracking_uri = cfg["mlflow"]["tracking_uri"]
    model_name = cfg["mlflow"]["model_name"]
    model_alias = cfg["mlflow"]["model_alias"]
    model_uri = f"models:/{model_name}@{model_alias}"

    df = validate_dataframe(pd.read_parquet(input_path), mode="inference")

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    model_version = client.get_model_version_by_alias(model_name, model_alias).version

    pipeline = mlflow.sklearn.load_model(model_uri)
    proba = pipeline.predict_proba(df[feature_cols])[:, 1]
    pred = (proba >= threshold).astype(int)

    out_df = df.copy()
    out_df["churn_proba"] = proba
    out_df["churn_pred"] = pred

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output_file, index=False)

    churn_count = int(out_df["churn_pred"].sum())
    churn_rate = float(out_df["churn_pred"].mean())
    avg_proba = float(out_df["churn_proba"].mean())

    print(
        "\n=== KET QUA CHAM DIEM (BATCH PREDICTION) ===\n"
        f"  Model        : {model_uri} (version {model_version})\n"
        f"  Tong so dong : {len(out_df):,}\n"
        f"  Du doan Churn: {churn_count:,} khach hang ({churn_rate:.2%})\n"
        f"  Xac suat TB  : {avg_proba:.2%}\n"
        f"  File xuat ra : {output_file}\n"
        "============================================\n"
    )
    return output_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm lô khách hàng churn từ MLflow Registry")
    parser.add_argument("--input", required=True, help="Đường dẫn file đầu vào (.parquet)")
    parser.add_argument("--output", required=True, help="Đường dẫn file kết quả (.parquet)")
    args = parser.parse_args()

    run_predict(args.input, args.output)


if __name__ == "__main__":
    main()