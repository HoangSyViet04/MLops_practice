"""
FILE: app/api.py - Dịch vụ REST API dự đoán Churn theo thời gian thực (Real-time Serving)

1. MỤC TIÊU:
   Cung cấp 2 endpoint HTTP để các hệ thống bên ngoài (Web/App/CRM) gửi thông tin
   1 khách hàng lên và nhận ngay xác suất rời bỏ (churn_probability).

2. TẠI SAO CẦN NÓ:
   - Dùng Pydantic để chặn dữ liệu JSON sai (vd: chi tiêu âm, gói cước lạ) trả về lỗi 422 ngay.
   - Dùng `lifespan` để tải sẵn model @champion 1 lần lúc khởi động server -> phản hồi cực nhanh.

3. LUỒNG HOẠT ĐỘNG:
   [Server Start] -> Tải models:/churn_batch_model@champion từ MLflow vào RAM (app.state.model)
   [POST /predict] -> Validate JSON bằng Pydantic -> Đổi thành DataFrame 1 dòng
                   -> Gọi predict_proba() -> Trả JSON xác suất & nhãn dự đoán (0/1).
"""

from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import load_config


# --- 1. ĐỊNH NGHĨA CẤU TRÚC DỮ LIỆU ĐẦU VÀO / ĐẦU RA (PYDANTIC) ---
class CustomerFeatures(BaseModel):
    customer_id: str | None = Field(default=None, examples=["CUST_999"])
    tenure_months: int = Field(..., ge=0, examples=[12])
    monthly_spend: float = Field(..., ge=0.0, examples=[65.5])
    support_tickets: int = Field(..., ge=0, examples=[3])
    days_since_last_active: int = Field(..., ge=0, examples=[20])
    plan_type: Literal["basic", "standard", "premium"] = Field(..., examples=["basic"])


class PredictionResponse(BaseModel):
    customer_id: str | None
    churn_probability: float
    churn_prediction: int
    threshold: float
    model_uri: str


# --- 2. VÒNG ĐỜI SERVER: LOAD MODEL 1 LẦN LÚC KHỞI ĐỘNG ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.threshold = cfg["model"]["prediction_threshold"]
    app.state.feature_cols = cfg["features"]["numeric"] + cfg["features"]["categorical"]

    tracking_uri = cfg["mlflow"]["tracking_uri"]
    model_name = cfg["mlflow"]["model_name"]
    model_alias = cfg["mlflow"]["model_alias"]
    model_uri = f"models:/{model_name}@{model_alias}"
    app.state.model_uri = model_uri

    # Nếu chưa có model sẵn (tránh ghi đè khi Pytest inject mock model), mới tải từ MLflow
    if getattr(app.state, "model", None) is None:
        mlflow.set_tracking_uri(tracking_uri)
        try:
            app.state.model = mlflow.sklearn.load_model(model_uri)
        except Exception as exc:
            app.state.model = None
            print(f"[WARNING] Khong tai duoc model tu {model_uri}: {exc}")

    yield


app = FastAPI(
    title="Churn Prediction API",
    description="Real-time API dự đoán xác suất khách hàng rời bỏ từ MLflow @champion",
    version="1.0.0",
    lifespan=lifespan,
)


# --- 3. CÁC ENDPOINT ---
@app.get("/health")
def health_check():
    """Kiểm tra dịch vụ còn sống và đã tải được model chưa."""
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng.")
    return {
        "status": "ok",
        "model_loaded": True,
        "model_uri": app.state.model_uri,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_single(customer: CustomerFeatures):
    """Nhận JSON thông tin 1 khách hàng và trả về xác suất churn."""
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng.")

    # Tạo DataFrame 1 dòng theo đúng thứ tự cột như lúc train
    input_df = pd.DataFrame([customer.model_dump(exclude={"customer_id"})])[
        app.state.feature_cols
    ]

    proba = float(model.predict_proba(input_df)[:, 1][0])
    pred = int(proba >= app.state.threshold)

    return PredictionResponse(
        customer_id=customer.customer_id,
        churn_probability=round(proba, 4),
        churn_prediction=pred,
        threshold=app.state.threshold,
        model_uri=app.state.model_uri,
    )