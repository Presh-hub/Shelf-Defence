

import json
import logging
import os
import tempfile
import uuid
from io import BytesIO
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

from src.input_validation import route_request

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
MODEL_PATH = PROJECT_DIR / "runs" / "lab02_baseline" / "weights" / "best.pt"
LOG_PATH = PROJECT_DIR / "reports" / "shelf_defense_predictions.jsonl"

MODEL_VERSION = "yolov8n-lab02-v1"
CONFIDENCE_THRESHOLD = 0.50
INFERENCE_CONFIDENCE = 0.25
IMAGE_SIZE = 320
PREPROCESSING_ID = "preprocessing-v1"

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("shelf_defense")

app = FastAPI(
    title="Shelf-Defense API",
    version="1.0.0",
    description="Shelf-Defense image validation and trained YOLOv8n inference.",
)

_model = None


def get_model():
    global _model

    if _model is None:
        _model = YOLO(str(MODEL_PATH))

    return _model


def append_jsonl(record: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOG_PATH.open("a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(record) + "\n")


def run_shelf_prediction(image_path: str) -> dict:
    try:
        model = get_model()

        results = model.predict(
            source=image_path,
            imgsz=IMAGE_SIZE,
            conf=INFERENCE_CONFIDENCE,
            device="cpu",
            verbose=False,
        )

        detections = []

        for box in results[0].boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            coordinates = [
                round(float(value), 2)
                for value in box.xyxy[0].tolist()
            ]

            detections.append({
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": round(confidence, 4),
                "box_xyxy": coordinates,
            })

        needs_review = (
            len(detections) == 0
            or any(
                item["confidence"] < CONFIDENCE_THRESHOLD
                for item in detections
            )
        )

        return {
            "model_inference_ran": True,
            "model": MODEL_VERSION,
            "image_size": IMAGE_SIZE,
            "inference_confidence": INFERENCE_CONFIDENCE,
            "review_threshold": CONFIDENCE_THRESHOLD,
            "detection_count": len(detections),
            "detections": detections,
            "needs_review": needs_review,
        }

    except Exception as error:
        LOGGER.exception("Shelf-Defense model inference failed")

        return {
            "model_inference_ran": False,
            "unavailable_reason": type(error).__name__,
        }


@app.get("/shelf-defense/health")
def health():
    return {
        "status": "ok",
        "service": "Shelf-Defense",
        "model": MODEL_VERSION,
        "model_loaded": _model is not None,
    }


@app.post("/shelf-defense/predict")
async def predict(
    file: UploadFile = File(...),
    source: str = Form(...),
    request_id: str = Form(default=""),
):
    started = perf_counter()
    resolved_id = request_id.strip() or str(uuid.uuid4())

    data = await file.read()
    filename = Path(file.filename or "uploaded_image").name

    image_format = Path(filename).suffix.lower().lstrip(".")
    width = 0
    height = 0
    decoded = False
    temporary_path = None

    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            decoded = True
            width, height = image.size

            if image.format == "JPEG":
                image_format = "jpg"
            elif image.format == "PNG":
                image_format = "png"
            else:
                image_format = (image.format or "").lower()

        suffix = ".jpg" if image_format == "jpg" else f".{image_format}"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            temporary_file.write(data)
            temporary_path = temporary_file.name

    except (UnidentifiedImageError, OSError, ValueError):
        decoded = False

    request = {
        "request_id": resolved_id,
        "input_ref": filename,
        "format": image_format,
        "width": width,
        "height": height,
        "source": source,
    }

    def prediction_callback(_request):
        if not decoded or temporary_path is None:
            return {
                "model_inference_ran": False,
                "unavailable_reason": "image_decode_failed",
            }

        return run_shelf_prediction(temporary_path)

    try:
        outcome = route_request(
            request,
            predict_callback=prediction_callback,
            runtime_preprocessing_id=PREPROCESSING_ID,
        )

        validation = outcome["validation"]
        prediction = outcome["prediction"]

        record = {
            "request_id": resolved_id,
            "input_ref": filename,
            "source": source,
            "image_decoded": decoded,
            "validation_rules": validation["rules"],
            "validation_status": validation["combined_status"],
            "action": validation["action"],
            "prediction_callback_called": outcome["prediction_callback_called"],
            "prediction_ran": outcome["prediction_ran"],
            "prediction": prediction,
            "model_version": MODEL_VERSION,
            "preprocessing_id": PREPROCESSING_ID,
            "latency_ms": round(
                (perf_counter() - started) * 1000, 2
            ),
        }

        append_jsonl(record)

        status_code = (
            200 if validation["combined_status"] == "pass" else 400
        )

        return JSONResponse(
            status_code=status_code,
            content=record,
        )

    except Exception as error:
        LOGGER.exception("Request processing failed")

        record = {
            "request_id": resolved_id,
            "input_ref": filename,
            "source": source,
            "image_decoded": decoded,
            "validation_status": "error",
            "action": "manual_shelf_inspection",
            "prediction_callback_called": False,
            "prediction_ran": False,
            "prediction": None,
            "error_type": type(error).__name__,
            "latency_ms": round(
                (perf_counter() - started) * 1000, 2
            ),
        }

        append_jsonl(record)

        return JSONResponse(
            status_code=500,
            content=record,
        )

    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)
