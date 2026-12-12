from pathlib import Path
import numpy as np
import pandas as pd


RAW_DATA_DIR = Path("data/raw")
RANDOM_SEED = 42


def _inject_missing(df: pd.DataFrame, rng: np.random.Generator, rate: float = 0.04) -> pd.DataFrame:
    """Cài sẵn một tỷ lệ nhỏ giá trị Null hợp lệ để test SimpleImputer và Pandera."""
    df = df.copy()
    n = len(df)
    for col in ["monthly_spend", "plan_type"]:
        mask = rng.random(n) < rate
        df.loc[mask, col] = np.nan
    return df


def _generate_base_features(
    n_rows: int,
    prefix: str,
    rng: np.random.Generator,
    drifted: bool = False,
) -> pd.DataFrame:
    customer_id = [f"{prefix}_{i:06d}" for i in range(1, n_rows + 1)]

    if not drifted:
        tenure_months = rng.integers(1, 73, size=n_rows)
        monthly_spend = np.round(rng.gamma(shape=4.0, scale=18.0, size=n_rows), 2)
        support_tickets = rng.poisson(lam=1.5, size=n_rows)
        days_since_last_active = rng.integers(0, 45, size=n_rows)
        plan_type = rng.choice(
            ["basic", "standard", "premium"],
            size=n_rows,
            p=[0.45, 0.35, 0.20],
        )
    else:
        # Cố tình tạo Data Drift mạnh ở Tháng 3 để Evidently bắt được
        tenure_months = rng.integers(1, 73, size=n_rows)
        monthly_spend = np.round(rng.gamma(shape=6.5, scale=22.0, size=n_rows) + 35.0, 2)
        support_tickets = rng.poisson(lam=4.2, size=n_rows)
        days_since_last_active = rng.integers(15, 90, size=n_rows)
        plan_type = rng.choice(
            ["basic", "standard", "premium"],
            size=n_rows,
            p=[0.15, 0.30, 0.55],
        )

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months.astype("int64"),
            "monthly_spend": monthly_spend.astype("float64"),
            "support_tickets": support_tickets.astype("int64"),
            "days_since_last_active": days_since_last_active.astype("int64"),
            "plan_type": pd.Series(plan_type, dtype="object"),
        }
    )
    return _inject_missing(df, rng, rate=0.04)


def _generate_churn_label(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Tạo nhãn churn có quy luật thật (logit) để mô hình học được tín hiệu."""
    spend_filled = df["monthly_spend"].fillna(df["monthly_spend"].median())
    plan_filled = df["plan_type"].fillna("basic")
    plan_risk = plan_filled.map({"basic": 0.7, "standard": 0.1, "premium": -0.6}).astype(float)

    logit = (
        -1.6
        - 0.035 * df["tenure_months"]
        + 0.48 * df["support_tickets"]
        + 0.045 * df["days_since_last_active"]
        - 0.008 * spend_filled
        + plan_risk
        + rng.normal(0.0, 0.45, size=len(df))
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    return pd.Series((rng.random(len(df)) < prob).astype("int64"), name="churn")


def main() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    # Tháng 1: Train (có nhãn churn)
    month_01 = _generate_base_features(10_000, prefix="M1", rng=rng, drifted=False)
    month_01["churn"] = _generate_churn_label(month_01, rng=rng)
    month_01.to_parquet(RAW_DATA_DIR / "month_01_train.parquet", index=False)

    # Tháng 2: Batch bình thường (không có nhãn churn)
    month_02 = _generate_base_features(3_000, prefix="M2", rng=rng, drifted=False)
    month_02.to_parquet(RAW_DATA_DIR / "month_02_batch.parquet", index=False)

    # Tháng 3: Batch bị Drift (không có nhãn churn)
    month_03 = _generate_base_features(3_000, prefix="M3", rng=rng, drifted=True)
    month_03.to_parquet(RAW_DATA_DIR / "month_03_drift.parquet", index=False)

    print(f"month_01_train: {month_01.shape}, churn_rate={month_01['churn'].mean():.2%}")
    print(f"month_02_batch: {month_02.shape}")
    print(f"month_03_drift: {month_03.shape}")


if __name__ == "__main__":
    main()