"""Kiểm thử tự động cho Sklearn + LightGBM Pipeline (src/train.py)."""

import numpy as np
import pandas as pd

from src.config import load_config
from src.train import build_pipeline


def test_pipeline_predict_proba_bounds_and_null_handling():
    cfg = load_config()
    num_cols = cfg["features"]["numeric"]
    cat_cols = cfg["features"]["categorical"]

    rng = np.random.default_rng(42)
    n = 120
    X_train = pd.DataFrame(
        {
            "tenure_months": rng.integers(1, 60, size=n),
            "monthly_spend": rng.uniform(10.0, 200.0, size=n),
            "support_tickets": rng.integers(0, 6, size=n),
            "days_since_last_active": rng.integers(0, 40, size=n),
            "plan_type": rng.choice(["basic", "standard", "premium"], size=n),
        }
    )
    y_train = pd.Series(rng.integers(0, 2, size=n))

    pipeline = build_pipeline(num_cols, cat_cols, "lgbm", {"n_estimators": 20, "verbose": -1})
    pipeline.fit(X_train, y_train)

    # Test trên dữ liệu có Null và có giá trị plan_type chưa từng thấy ('vip')
    X_test = pd.DataFrame(
        {
            "tenure_months": [10, 24],
            "monthly_spend": [np.nan, 120.0],
            "support_tickets": [2, 0],
            "days_since_last_active": [15, 3],
            "plan_type": ["basic", "vip"],
        }
    )
    proba = pipeline.predict_proba(X_test)[:, 1]

    assert len(proba) == 2
    assert not np.isnan(proba).any()
    assert ((proba >= 0.0) & (proba <= 1.0)).all()