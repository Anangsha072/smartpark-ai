# SmartPark AI

YOLO + OpenCV parking-slot occupancy detection, with manual slot selection, image/video processing, CSV reports, and a small FastAPI interface.

## 1. Setup (Windows PowerShell)

```powershell
cd C:\Users\HP\OneDrive\Desktop\smartpark-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Add your media

- Put the reference parking image in `images\parking.jpg`.
- Put the video from the same fixed camera in `videos\parking.mp4`.
- The included `parking_configs\slots.json` contains the 114 slots previously selected.

**Important:** Your existing slot coordinates are tied to the reference image's original pixel dimensions and camera view. Do not resize, crop, rotate, or change the camera view. If the video has a different resolution or view, select the slots again on a frame from that video.

## 3. Select or update parking slots

```powershell
python run.py --select --image images/parking.jpg
```

Mouse: drag a rectangle around each parking bay.
- `S`: save
- `U`: undo
- `R`: reset
- `Q`: quit

The selector saves the image dimensions with the slot coordinates. It also assigns unique IDs when you redraw the layout.

## 4. Detect occupancy in an image

```powershell
python run.py --image images/parking.jpg
```

## 5. Detect occupancy in a video

```powershell
python run.py --video videos/parking.mp4
```

Press `Q` in the video preview to stop early.

## 6. Process image and video together

```powershell
python run.py --image images/parking.jpg --video videos/parking.mp4
```

To save without opening preview windows, add `--no-display`.

## 7. Outputs

- Annotated image/video: `outputs/`
- CSV reports: `reports/parking_image_report.csv` and `reports/parking_video_report.csv`
- Saved parking layout: `parking_configs/slots.json`

Green means vacant; red means occupied. Cyan boxes show YOLO vehicle detections.

## 8. FastAPI

```powershell
uvicorn app.main:app --reload
```

Open:
- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/api/slots`
- `http://127.0.0.1:8000/docs`

The API currently exposes health and saved-slot information. Image/video processing is run through `run.py`; API upload and live-stream endpoints can be added after the local pipeline is validated.

## Occupancy logic

YOLO detects COCO vehicle classes (car, motorcycle, bus, truck). A slot is considered occupied if a vehicle box's centre falls inside the slot or if its intersection covers at least 20% of the slot rectangle. This is an initial heuristic; test on your camera footage and tune `SLOT_OVERLAP_THRESHOLD` in `app/core/config.py` if needed.

## Limitations

- This starter assumes a fixed camera.
- Rectangular slot regions are used. Angled or irregular spaces may need polygon regions.
- Detection accuracy depends on visibility, lighting, camera angle, model confidence, and the accuracy of the manually selected regions.
- The included slot file is your previous layout; it is not verified against the video until you run it.
