
import json
import logging
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from app.services.processor import ParkingProcessor


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="SmartPark AI API",
    description="AI-powered parking slot availability detection",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to SmartPark AI API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/api/parking/status")
def get_parking_status():
    """Return the latest parking availability results."""

    status_file = OUTPUT_DIR / "latest_status.json"

    if not status_file.exists():
        raise HTTPException(
            status_code=404,
            detail="No parking analysis has been performed yet."
        )

    with open(status_file, "r", encoding="utf-8") as file:
        return json.load(file)


@app.post("/api/parking/analyze")
async def analyze_parking(
    video: UploadFile = File(...)
):
    """
    Upload a parking video and run the existing
    SmartPark AI detection pipeline.
    """

    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv"}

    extension = Path(video.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    unique_filename = f"{uuid.uuid4().hex}{extension}"
    video_path = UPLOAD_DIR / unique_filename

    try:
        # Save uploaded video
        with open(video_path, "wb") as file:
            while chunk := await video.read(1024 * 1024):
                file.write(chunk)

        await video.close()

        logger.info("Video uploaded: %s", video_path)

        # Run the existing AI processing pipeline
        processor = ParkingProcessor()

        results = await run_in_threadpool(
            processor.process_video,
            str(video_path)
        )

        logger.info("Parking analysis completed.")

        return {
            "message": "Parking analysis completed successfully.",
            "uploaded_video": unique_filename,
            "results": jsonable_encoder(results)
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Parking analysis failed.")

        raise HTTPException(
            status_code=500,
            detail=f"Parking analysis failed: {str(error)}"
        )


@app.get("/api/parking/video/{filename}")
def get_processed_video(filename: str):
    """Serve a processed parking video."""

    # Prevent directory traversal
    if Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    video_path = OUTPUT_DIR / filename

    if not video_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Processed video not found."
        )

    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=filename
    )
