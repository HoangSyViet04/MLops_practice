import os
from pathlib import Path
from typing import Any
import yaml


DEFAULT_CONFIG_PATH = Path("configs/params.yaml")


def load_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Đọc cấu hình từ params.yaml và ưu tiên biến môi trường cho MLFLOW_TRACKING_URI."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    env_mlflow_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_mlflow_uri:
        config["mlflow"]["tracking_uri"] = env_mlflow_uri

    return config