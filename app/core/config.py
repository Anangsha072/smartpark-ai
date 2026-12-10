
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parents[2]

VIDEO_DIR = BASE_DIR / "videos"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"
CONFIG_DIR = BASE_DIR / "parking_configs"

SLOTS_FILE = CONFIG_DIR / "slots.json"

MODEL_NAME = "geotrax_hbb_yolov8s_1920_v1.pt"

CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.15"))
IMAGE_SIZE = int(os.getenv("YOLO_IMAGE_SIZE", "1920"))

TILE_SIZE = None
TILE_OVERLAP = None

# Minimum percentage of a parking slot covered by a vehicle box
SLOT_OVERLAP_THRESHOLD = 0.15

for directory in [VIDEO_DIR, OUTPUT_DIR, REPORT_DIR, CONFIG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


