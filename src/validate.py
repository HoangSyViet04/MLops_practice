import argparse
import pandas as pd
import pandera as pa
from pandera.typing import Series

from src.config import load_config


def _check_null_ratio(max_ratio: float) -> pa.Check:
    return pa.Check(
        lambda s: s.isna().mean() < max_ratio,
        error=f"Tỷ lệ Null vượt quá ngưỡng cho phép ({max_ratio:.0%})",
    )


def build_schema(mode: str = "inference", max_null_ratio: float = 0.15) -> pa.DataFrameSchema:
    cfg = load_config()
    allowed_plans = cfg["features"]["allowed_plan_types"]
    null_check = _check_null_ratio(max_null_ratio)

    columns = {
        "customer_id": pa.Column(
            str,
            nullable=False,
            unique=True,
            checks=pa.Check.str_length(min_value=1),
        ),
        "tenure_months": pa.Column(
            int,
            nullable=True,
            checks=[pa.Check.ge(0), null_check],
        ),
        "monthly_spend": pa.Column(
            float,
            nullable=True,
            checks=[pa.Check.ge(0.0), null_check],
        ),
        "support_tickets": pa.Column(
            int,
            nullable=True,
            checks=[pa.Check.ge(0), null_check],
        ),
        "days_since_last_active": pa.Column(
            int,
            nullable=True,
            checks=[pa.Check.ge(0), null_check],
        ),
        "plan_type": pa.Column(
            str,
            nullable=True,
            checks=[pa.Check.isin(allowed_plans), null_check],
        ),
    }

    if mode == "train":
        columns["churn"] = pa.Column(
            int,
            nullable=False,
            checks=pa.Check.isin([0, 1]),
        )
    elif mode != "inference":
        raise ValueError(f"mode không hợp lệ: {mode}. Chỉ nhận 'train' hoặc 'inference'.")

    return pa.DataFrameSchema(columns=columns, strict=True, coerce=False)


def validate_dataframe(df: pd.DataFrame, mode: str = "inference") -> pd.DataFrame:
    cfg = load_config()
    max_null_ratio = cfg["features"]["max_null_ratio"]
    schema = build_schema(mode=mode, max_null_ratio=max_null_ratio)
    return schema.validate(df, lazy=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra schema dữ liệu bằng Pandera")
    parser.add_argument("--input", required=True, help="Đường dẫn file .parquet")
    parser.add_argument("--mode", choices=["train", "inference"], default="inference")
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    validate_dataframe(df, mode=args.mode)
    print(f"[OK] {args.input} đạt chuẩn schema ({args.mode}), shape={df.shape}")


if __name__ == "__main__":
    main()