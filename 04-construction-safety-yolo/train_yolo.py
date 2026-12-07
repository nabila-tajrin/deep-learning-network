"""
Lab 2 — Construction safety gear detection with YOLOv8

Matches the Lab 2 Colab pipeline (Ultralytics YOLO train on PPE dataset).
Does not re-ship the full Colab notebook (see dedicated YOLO repo).
"""

from __future__ import annotations

import logging
from pathlib import Path

from ultralytics import YOLO

# Paths (edit as needed)
BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "data.yaml"
PROJECT_DIR = BASE_DIR / "runs" / "train"
RUN_NAME = "construction-safety-gear"
LOG_FILE = BASE_DIR / "train_logs.log"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def train_model(
    data_yaml: Path = DATA_YAML,
    epochs: int = 5,
    imgsz: int = 640,
    batch: int = 16,
    lr0: float = 0.001,
) -> None:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing {data_yaml}. Update paths and class names first.")

    model = YOLO("yolov8n.pt")  # pretrained nano weights
    try:
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            project=str(PROJECT_DIR),
            name=RUN_NAME,
            optimizer="Adam",
            lr0=lr0,
            workers=4,
        )
        logger.info("Training completed successfully.")
        print("Training finished. Weights under:", PROJECT_DIR / RUN_NAME / "weights")
    except Exception as exc:
        logger.error("Training failed: %s", exc)
        raise


if __name__ == "__main__":
    train_model()
