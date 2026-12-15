# SmartPark AI – Intelligent Parking Slot Detection and Availability Monitoring

SmartPark AI is a computer vision-based parking management system that detects vehicles in parking areas and determines parking-slot availability using a pretrained YOLO-based aerial vehicle detection model.

The system combines **Geo-trax YOLOv8s, OpenCV, Python, and FastAPI** to process parking videos, identify vehicles, calculate parking-slot occupancy, and generate annotated output videos with real-time-style availability statistics.

## Key Features

- **Vehicle Detection:** Uses the Geo-trax YOLOv8s model to detect cars, buses, trucks, and motorcycles.
- **Parking Slot Annotation:** Supports manually defined parking-slot coordinates stored in JSON format.
- **Occupancy Detection:** Determines whether individual parking slots are occupied or available by comparing vehicle detections with marked parking regions.
- **Availability Statistics:** Calculates total slots, occupied slots, available slots, and parking availability percentage.
- **Video Processing:** Processes parking videos and generates annotated output videos.
- **FastAPI Backend:** Exposes REST API endpoints for uploading videos, triggering parking analysis, and retrieving results.
- **CSV Reports:** Generates parking status summaries and individual slot reports.
- **JSON Output:** Stores the latest parking availability statistics in JSON format.

## System Architecture

```text
              Input Parking Video
                      |
                      v
             FastAPI Backend
                      |
                      v
             Parking Processor
                      |
             +--------+--------+
             |                 |
             v                 v
       Geo-trax YOLOv8s    Slot Coordinates
       Vehicle Detection   (slots.json)
             |                 |
             +--------+--------+
                      |
                      v
             Occupancy Calculation
                      |
                      v
              Parking Slot Status
                      |
             +--------+---------+
             |        |         |
             v        v         v
          Occupied  Available  Statistics
             |        |         |
             +--------+---------+
                      |
                      v
             Annotated Output Video
                      |
                      v
              CSV / JSON Reports
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Geo-trax YOLOv8s | Vehicle detection |
| Ultralytics | YOLO model inference |
| OpenCV | Video processing and annotation |
| NumPy | Image and numerical operations |
| FastAPI | REST API backend |
| Uvicorn | ASGI server |
| Hugging Face Hub | Pretrained model download |
| JSON | Parking-slot coordinate configuration and results |
| CSV | Parking availability reports |

## Project Structure

```text
smartpark-ai/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py
│   │
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── slot_io.py
│   │   ├── vehicle_detector.py
│   │   └── occupancy.py
│   │
│   └── services/
│       └── processor.py
│
├── parking_configs/
│   └── slots.json
│
├── videos/
│   └── parking.mp4
│
├── uploads/
│
├── outputs/
│
├── reports/
│
├── run.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How It Works

### 1. Vehicle Detection

The system uses the pretrained **Geo-trax YOLOv8s aerial vehicle detection model** from Hugging Face.

Model repository: [rfonod/geo-trax](https://huggingface.co/rfonod/geo-trax)

The model detects the following vehicle classes:

- Car
- Bus
- Truck
- Motorcycle

The model is downloaded automatically when the vehicle detector is initialized.

### 2. Parking Slot Annotation

Parking spaces are represented using manually defined coordinates.

The coordinates are stored in:

```text
parking_configs/slots.json
```

Each parking slot has a defined position and dimensions, which are used during occupancy calculations.

### 3. Occupancy Calculation

The detected vehicle bounding boxes are compared against the marked parking-slot regions.

Based on their spatial overlap, each parking slot is classified as:

- **Occupied:** A vehicle is detected within the parking slot.
- **Available:** No qualifying vehicle detection is found within the parking slot.

### 4. Availability Calculation

The system calculates:

```text
Total Slots = Occupied Slots + Available Slots

Availability Percentage =
(Available Slots / Total Slots) * 100
```

### 5. Video Annotation and Reports

The processed video displays:

- Red rectangles for occupied parking slots.
- Green rectangles for available parking slots.
- Parking availability statistics.

The system also generates CSV and JSON reports containing parking analysis results.

## Demo

### SmartPark AI – Parking Slot Detection

![SmartPark AI Parking Detection Demo](demo/parking_result.gif)
## Installation and Setup

### Prerequisites

- Python 3.10 or later (a compatible Python environment is recommended).
- Git.
- Internet connection for downloading the pretrained model.
- VS Code (recommended).

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/smartpark-ai.git
```

Navigate into the project:

```bash
cd smartpark-ai
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Parking Slots

Place your parking-slot coordinate configuration in:

```text
parking_configs/slots.json
```

The slot coordinates must correspond to the camera view and video resolution being processed.

### 5. Run Parking Detection

To process a parking video using the Python application:

```bash
python run.py --video videos/parking.mp4
```

The application will process the video and generate the corresponding output files.

## Running the FastAPI Backend

Start the API server from the project root:

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### Interactive API Documentation

Open:

```text
http://127.0.0.1:8000/docs
```

FastAPI provides interactive API documentation through Swagger UI.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check API status |
| POST | `/api/parking/analyze` | Upload a parking video and run analysis |
| GET | `/api/parking/status` | Retrieve the latest parking statistics |
| GET | `/api/parking/video/{filename}` | Retrieve the processed video |

### Upload and Analyze a Parking Video

**Endpoint:**

```http
POST /api/parking/analyze
```

The endpoint accepts a video file through multipart form data and invokes the existing parking-processing pipeline.

Example API workflow:

1. Start the FastAPI server.
2. Open `/docs`.
3. Select `POST /api/parking/analyze`.
4. Click `Try it out`.
5. Upload a parking video.
6. Click `Execute`.
7. Retrieve the parking analysis response.

## Generated Outputs

The application generates the following output files:

| File | Description |
|---|---|
| `outputs/parking_result.mp4` | Annotated parking video |
| `outputs/latest_status.json` | Latest parking availability statistics |
| `reports/parking_status.csv` | Frame-wise parking availability summary |
| `reports/parking_slot_report.csv` | Individual parking-slot status report |

## Example Results

The following are example result fields returned by the parking analysis:

```json
{
    "total_slots": 340,
    "occupied_slots": 227,
    "available_slots": 113,
    "availability_percentage": 33.24
}
```

*These values are illustrative and will vary depending on the input video and parking-slot annotations.*

## Important Considerations and Limitations

- Parking-slot coordinates are manually annotated and stored in JSON format.
- Slot coordinates are specific to the corresponding camera view and image resolution.
- Videos from different camera angles or positions may require separate parking-slot annotations.
- Vehicle detection performance depends on video quality, camera angle, lighting, and vehicle visibility.
- Occupancy calculations depend on the accuracy of vehicle detections and slot coordinates.
- The reported availability is an algorithmic estimate and should be validated against actual parking conditions.
- Vehicle departure detection depends on persistent tracking IDs and may be affected by occlusion, temporary detection failures, or ID switches.
- A vehicle disappearing from the camera view does not always indicate an actual departure; a configurable confirmation period is used to reduce false departure events.
- Departure detection is limited to vehicles successfully associated with annotated parking slots.

## Future Improvements

- Develop a web-based parking management dashboard.
- Support multiple CCTV cameras and independent parking configurations.
- Implement real-time CCTV stream processing.
- Improve occupancy estimation using image-based slot verification.
- Store parking history and availability records in PostgreSQL.
- Add parking analytics and historical availability visualizations.
- Implement user authentication and parking management features.
- Improve vehicle tracking and departure detection using ByteTrack.
- Enhance parking-slot occupancy updates using persistent vehicle tracking IDs.
- Implement event-based notifications when vehicles enter or leave parking spaces.

## Author

**Anangsha Das**

GitHub: [Anangsha072](https://github.com/Anangsha072)

---

*SmartPark AI – Making parking management smarter through computer vision.*

