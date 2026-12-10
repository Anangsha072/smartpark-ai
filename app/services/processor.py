
import cv2
import csv
import json

from pathlib import Path

from app.detection.vehicle_detector import VehicleDetector
from app.detection.occupancy import calculate_slot_occupancy
from app.detection.slot_io import load_slots


BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"
SLOTS_FILE = BASE_DIR / "parking_configs" / "slots.json"

MODEL_NAME = "yolo11n.pt"

CONFIDENCE = 0.10
IMAGE_SIZE = 960

TILE_SIZE = 1280
TILE_OVERLAP = 0.20

SLOT_OVERLAP_THRESHOLD = 0.15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


class ParkingProcessor:

    def __init__(self):

        print("Loading YOLO model...")

        self.detector = VehicleDetector(
            model_name=MODEL_NAME,
            confidence=CONFIDENCE,
            image_size=IMAGE_SIZE,
            tile_size=TILE_SIZE,
            tile_overlap=TILE_OVERLAP
        )

        print("YOLO model loaded.")

    def _load_frame_slots(self, frame):

        height, width = frame.shape[:2]

        return load_slots(
            SLOTS_FILE,
            frame_width=width,
            frame_height=height
        )

    def _process_frame(self, frame, slots):

        detections = self.detector.detect(frame)

        slot_results = calculate_slot_occupancy(
            slots,
            detections,
            threshold=SLOT_OVERLAP_THRESHOLD
        )

        occupied = 0
        available = 0

        for slot, result in zip(slots, slot_results):

            x = slot["x"]
            y = slot["y"]
            w = slot["w"]
            h = slot["h"]

            if result["status"] == "occupied":

                color = (0, 0, 255)
                occupied += 1
                label = "OCCUPIED"

            else:

                color = (0, 255, 0)
                available += 1
                label = "AVAILABLE"

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                3
            )

            cv2.putText(
                frame,
                f"{slot['id']} - {label}",
                (x, max(25, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        total = len(slots)

        percentage = (
            available / total * 100
            if total else 0
        )

        summary = (
            f"Total: {total} | "
            f"Occupied: {occupied} | "
            f"Available: {available} | "
            f"Free: {percentage:.1f}%"
        )

        cv2.rectangle(
            frame,
            (15, 15),
            (1050, 75),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            summary,
            (25, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        return {
            "total_slots": total,
            "occupied_slots": occupied,
            "available_slots": available,
            "availability_percentage": round(percentage, 2),
            "slot_results": slot_results,
            "vehicle_detections": len(detections)
        }

    def _create_video_writer(
        self,
        output_path,
        fps,
        width,
        height
    ):

        # First try MP4.
        codecs = [
            ("mp4v", ".mp4"),
            ("XVID", ".avi"),
            ("MJPG", ".avi")
        ]

        for codec, extension in codecs:

            current_path = output_path.with_suffix(extension)

            print(f"Trying video codec: {codec}")

            fourcc = cv2.VideoWriter_fourcc(*codec)

            writer = cv2.VideoWriter(
                str(current_path),
                fourcc,
                fps,
                (width, height)
            )

            if writer.isOpened():

                print("Video writer initialized successfully.")
                print("Output format:", codec)
                print("Output path:", current_path)

                return writer, current_path

            writer.release()

        raise RuntimeError(
            "Could not create output video using MP4V, XVID or MJPG. "
            "Check your OpenCV video codec support."
        )

    def process_video(self, video_path):

        video_path = Path(video_path)

        if not video_path.is_absolute():
            video_path = BASE_DIR / video_path

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        slots = load_slots(
            SLOTS_FILE,
            frame_width=width,
            frame_height=height
        )

        requested_output = (
            OUTPUT_DIR /
            f"{video_path.stem}_result.mp4"
        )

        summary_path = REPORT_DIR / "parking_status.csv"

        detail_path = (
            REPORT_DIR /
            f"{video_path.stem}_slot_report.csv"
        )

        try:

            writer, output_path = self._create_video_writer(
                requested_output,
                fps,
                width,
                height
            )

        except Exception:

            cap.release()
            raise

        frame_number = 0
        final_result = None

        print("\nStarting parking-slot availability detection...")
        print("Video resolution:", width, "x", height)
        print("Total marked slots:", len(slots))

        try:

            with open(
                summary_path,
                "w",
                newline="",
                encoding="utf-8"
            ) as csvfile:

                csv_writer = csv.writer(csvfile)

                csv_writer.writerow([
                    "Frame",
                    "Video Timestamp",
                    "Total Slots",
                    "Occupied Slots",
                    "Available Slots",
                    "Availability Percentage"
                ])

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    result = self._process_frame(
                        frame,
                        slots
                    )

                    writer.write(frame)

                    video_seconds = frame_number / fps

                    minutes = int(video_seconds // 60)
                    seconds = video_seconds % 60

                    timestamp = (
                        f"{minutes:02d}:{seconds:05.2f}"
                    )

                    csv_writer.writerow([
                        frame_number,
                        timestamp,
                        result["total_slots"],
                        result["occupied_slots"],
                        result["available_slots"],
                        result["availability_percentage"]
                    ])

                    final_result = result

                    frame_number += 1

                    if frame_number % 25 == 0:

                        print(
                            f"Processed {frame_number} frames | "
                            f"Occupied: {result['occupied_slots']} | "
                            f"Available: {result['available_slots']} | "
                            f"Vehicles detected: {result['vehicle_detections']}"
                        )

        finally:

            cap.release()
            writer.release()

        if final_result is None:
            raise RuntimeError(
                "No video frames were processed."
            )

        # Save final per-slot status.
        with open(
            detail_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            csv_writer = csv.writer(f)

            csv_writer.writerow([
                "Slot ID",
                "Status"
            ])

            for item in final_result["slot_results"]:

                csv_writer.writerow([
                    item["slot_id"],
                    item["status"]
                ])

        # Save latest status as JSON.
        status_path = OUTPUT_DIR / "latest_status.json"

        with open(
            status_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                final_result,
                f,
                indent=4
            )

        return {
            "Total Slots": final_result["total_slots"],
            "Occupied Slots": final_result["occupied_slots"],
            "Available Slots": final_result["available_slots"],
            "Availability Percentage": (
                final_result["availability_percentage"]
            ),
            "Frames Processed": frame_number,
            "Output Video": str(output_path),
            "Summary CSV": str(summary_path),
            "Slot Report": str(detail_path),
            "Latest Status JSON": str(status_path)
        }

    def process_image(self, image_path):

        image_path = Path(image_path)

        if not image_path.is_absolute():
            image_path = BASE_DIR / image_path

        frame = cv2.imread(str(image_path))

        if frame is None:
            raise FileNotFoundError(
                f"Could not read image: {image_path}"
            )

        slots = self._load_frame_slots(frame)

        result = self._process_frame(
            frame,
            slots
        )

        output_path = (
            OUTPUT_DIR /
            f"{image_path.stem}_result.jpg"
        )

        cv2.imwrite(
            str(output_path),
            frame
        )

        return {
            "Total Slots": result["total_slots"],
            "Occupied Slots": result["occupied_slots"],
            "Available Slots": result["available_slots"],
            "Availability Percentage": (
                result["availability_percentage"]
            ),
            "Output Image": str(output_path)
        }
