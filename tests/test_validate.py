"""Kiểm thử tự động cho module kiểm chuẩn dữ liệu Pandera (src/validate.py)."""

import numpy as np
import pandas as pd
import pandera as pa
import pytest

from src.validate import validate_dataframe


def _make_valid_df(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [f"C_{i:03d}" for i in range(n)],
            "tenure_months": [12] * n,
            "monthly_spend": [50.0] * n,
            "support_tickets": [1] * n,
            "days_since_last_active": [10] * n,
            "plan_type": ["basic"] * n,
        }
    )


def test_valid_inference_data_with_small_nulls_passes():
    df = _make_valid_df(20)
    df.loc[0, "monthly_spend"] = np.nan  # 5% Null (< 15%) -> hợp lệ
    result = validate_dataframe(df, mode="inference")
    assert len(result) == 20


def test_missing_column_raises_error():
    df = _make_valid_df(10).drop(columns=["plan_type"])
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(df, mode="inference")


def test_negative_monthly_spend_raises_error():
    df = _make_valid_df(10)
    df.loc[0, "monthly_spend"] = -5.0
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(df, mode="inference")


def test_invalid_plan_type_raises_error():
    df = _make_valid_df(10)
    df.loc[0, "plan_type"] = "enterprise_unknown"
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(df, mode="inference")


def test_excessive_nulls_raises_error():
    df = _make_valid_df(10)
    df.loc[0:2, "monthly_spend"] = np.nan  # 30% Null (>= 15%) -> phải chặn
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(df, mode="inference")