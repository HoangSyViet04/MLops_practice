"""Kiểm thử tự động cho FastAPI endpoints (app/api.py) bằng mock model."""

import numpy as np
from fastapi.testclient import TestClient

from app.api import app


class _DummyModel:
    """Mô hình giả lập luôn trả về xác suất churn = 0.72 để test API độc lập với MLflow."""

    def predict_proba(self, df):
        n = len(df)
        return np.tile([0.28, 0.72], (n, 1))


def test_health_and_predict_with_mock_model():
    app.state.model = _DummyModel()
    with TestClient(app) as client:
        # 1. Test /health
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        # 2. Test /predict hợp lệ
        payload = {
            "customer_id": "CUST_TEST_01",
            "tenure_months": 6,
            "monthly_spend": 45.0,
            "support_tickets": 4,
            "days_since_last_active": 25,
            "plan_type": "basic",
        }
        pred_res = client.post("/predict", json=payload)
        assert pred_res.status_code == 200
        body = pred_res.json()
        assert body["churn_probability"] == 0.72
        assert body["churn_prediction"] == 1

        # 3. Test /predict với dữ liệu sai (monthly_spend âm) -> Pydantic phải chặn với mã 422
        bad_payload = {**payload, "monthly_spend": -10.0}
        bad_res = client.post("/predict", json=bad_payload)
        assert bad_res.status_code == 422