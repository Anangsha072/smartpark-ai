
import json
import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException

from app.core.config import (
    SLOTS_FILE,
    OUTPUT_DIR
)

from app.detection.slot_io import load_slots
from app.services.processor import ParkingProcessor


app = FastAPI(
    title="SmartPark AI",
    description="AI-based parking slot occupancy detection",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "project": "SmartPark AI",
        "message": "Parking detection API is running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/api/slots")
def get_slots():
    try:
        slots = load_slots(SLOTS_FILE)

        return {
            "total_slots": len(slots),
            "slots": slots
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@app.get("/api/status")
def get_status():
    status_file = OUTPUT_DIR / "latest_status.json"

    if not status_file.exists():
        raise HTTPException(
            status_code=404,
            detail="No parking status available. Process a video first."
        )

    with status_file.open(
        "r", encoding="utf-8"
    ) as file:
        return json.load(file)


def save_upload(upload: UploadFile, allowed_extensions):
    suffix = Path(upload.filename or "").suffix.lower()

    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}"
        )

    upload_dir = OUTPUT_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    destination = upload_dir / f"{uuid4().hex}{suffix}"

    with destination.open("wb") as buffer:
        shutil.copyfileobj(upload.file, buffer)

    return destination


@app.post("/api/process/video")
async def process_video(file: UploadFile = File(...)):
    video_path = save_upload(
        file,
        {".mp4", ".avi", ".mov", ".mkv"}
    )

    try:
        processor = ParkingProcessor()
        return processor.process_video(video_path)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/api/process/image")
async def process_image(file: UploadFile = File(...)):
    image_path = save_upload(
        file,
        {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    try:
        processor = ParkingProcessor()
        return processor.process_image(image_path)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
