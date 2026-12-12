import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Dùng backend không cần màn hình để chạy an toàn trong Docker/CI
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config
from src.validate import validate_dataframe


def build_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    model_type: str,
    model_params: dict,
) -> Pipeline:
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if model_type == "logreg":
        num_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    if model_type == "lgbm":
        classifier = LGBMClassifier(**model_params)
    elif model_type == "logreg":
        classifier = LogisticRegression(**model_params)
    else:
        raise ValueError(f"model_type không hỗ trợ: {model_type}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def save_confusion_matrix_plot(y_true, y_pred, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stay (0)", "Churn (1)"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Validation Confusion Matrix")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện Churn Pipeline và log lên MLflow")
    parser.add_argument("--model-type", choices=["lgbm", "logreg"], default="lgbm")
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--c-value", type=float, default=1.0, help="Tham số C cho LogisticRegression")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config()
    train_path = Path(cfg["data"]["train_path"])
    ref_path = Path(cfg["data"]["reference_path"])

    numeric_features = cfg["features"]["numeric"]
    categorical_features = cfg["features"]["categorical"]
    feature_cols = numeric_features + categorical_features
    target_col = cfg["features"]["target_col"]
    threshold = cfg["model"]["prediction_threshold"]

    df = validate_dataframe(pd.read_parquet(train_path), mode="train")
    X = df[feature_cols]
    y = df[target_col]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=cfg["split"]["test_size"], stratify=y, random_state=cfg["seed"]
    )

    if args.model_type == "lgbm":
        model_params = dict(cfg["model"]["lgbm_params"])
        if args.n_estimators is not None:
            model_params["n_estimators"] = args.n_estimators
        if args.learning_rate is not None:
            model_params["learning_rate"] = args.learning_rate
        if args.max_depth is not None:
            model_params["max_depth"] = args.max_depth
    else:
        model_params = {"C": args.c_value, "max_iter": 1000, "random_state": cfg["seed"]}

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    run_name = args.run_name or f"{args.model_type}_run"
    with mlflow.start_run(run_name=run_name):
        pipeline = build_pipeline(numeric_features, categorical_features, args.model_type, model_params)
        pipeline.fit(X_train, y_train)

        val_proba = pipeline.predict_proba(X_val)[:, 1]
        val_pred = (val_proba >= threshold).astype(int)

        metrics = {
            "roc_auc": float(roc_auc_score(y_val, val_proba)),
            "pr_auc": float(average_precision_score(y_val, val_proba)),
            "f1_score": float(f1_score(y_val, val_pred)),
        }

        mlflow.log_param("model_type", args.model_type)
        mlflow.log_param("threshold", threshold)
        mlflow.log_params(model_params)
        mlflow.log_metrics(metrics)

        cm_path = Path("reports/tmp_confusion_matrix.png")
        save_confusion_matrix_plot(y_val, val_pred, cm_path)
        mlflow.log_artifact(str(cm_path), artifact_path="plots")
        cm_path.unlink(missing_ok=True)

        signature = infer_signature(X_train, pipeline.predict_proba(X_train)[:, 1])
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            input_example=X_train.head(5),
        )

        print(
            f"[MLflow Run: {run_name}] "
            f"roc_auc={metrics['roc_auc']:.4f} | pr_auc={metrics['pr_auc']:.4f} | f1={metrics['f1_score']:.4f}"
        )

    # Cập nhật tập mốc chuẩn cho Phase 3
    ref_df = X_val.copy()
    ref_df["churn_proba"] = val_proba
    ref_df["churn_pred"] = val_pred
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_df.to_parquet(ref_path, index=False)


if __name__ == "__main__":
    main()