import json
from pathlib import Path
import cv2

from app.core.config import SLOTS_FILE, OVERLAP_THRESHOLD
from app.detection.vehicle_detector import VehicleDetector


def load_slots(slots_path=SLOTS_FILE):
    path = Path(slots_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Parking layout not found: {path}. Run slot selection first."
        )

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Supports both the earlier list format and the newer metadata format.
    if isinstance(data, list):
        return data, None, None
    if isinstance(data, dict) and "slots" in data:
        return data["slots"], data.get("image_width"), data.get("image_height")

    raise ValueError("slots.json must contain a list of slots or an object with a 'slots' list.")


def slot_is_occupied(slot, detections, overlap_threshold=OVERLAP_THRESHOLD):
    sx1 = slot["x"]
    sy1 = slot["y"]
    sx2 = sx1 + slot["width"]
    sy2 = sy1 + slot["height"]
    slot_area = max(1, (sx2 - sx1) * (sy2 - sy1))

    for detection in detections:
        vx1, vy1, vx2, vy2 = detection["bbox"]

        # A vehicle whose centre is inside the slot is a strong occupancy signal.
        center_x = (vx1 + vx2) / 2
        center_y = (vy1 + vy2) / 2
        center_inside = sx1 <= center_x <= sx2 and sy1 <= center_y <= sy2

        ix1, iy1 = max(sx1, vx1), max(sy1, vy1)
        ix2, iy2 = min(sx2, vx2), min(sy2, vy2)
        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        if center_inside or (intersection / slot_area) >= overlap_threshold:
            return True

    return False


class ParkingOccupancyProcessor:
    def __init__(self, detector=None, slots_path=SLOTS_FILE):
        self.slots, self.reference_width, self.reference_height = load_slots(slots_path)
        if not self.slots:
            raise ValueError("No parking slots found. Select and save slots first.")
        self.detector = detector or VehicleDetector()

    def validate_frame_size(self, frame):
        height, width = frame.shape[:2]
        if self.reference_width and self.reference_height:
            if width != self.reference_width or height != self.reference_height:
                raise ValueError(
                    f"Input frame is {width}x{height}, but slots were selected on "
                    f"{self.reference_width}x{self.reference_height}. Use the same "
                    "camera view and resolution, or reselect the slots on this input."
                )

        max_x = max(s["x"] + s["width"] for s in self.slots)
        max_y = max(s["y"] + s["height"] for s in self.slots)
        if max_x > width or max_y > height:
            raise ValueError(
                f"Some saved slot coordinates exceed the input frame ({width}x{height}). "
                "The slot layout and input video/image do not match."
            )

    def process_frame(self, frame):
        self.validate_frame_size(frame)
        detections = self.detector.detect(frame)

        statuses = []
        occupied_count = 0

        for slot in self.slots:
            occupied = slot_is_occupied(slot, detections)
            status = "Occupied" if occupied else "Vacant"
            if occupied:
                occupied_count += 1
            statuses.append({**slot, "status": status})

        annotated = frame.copy()

        # Draw YOLO vehicle boxes.
        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            label = f"{detection['class_name']} {detection['confidence']:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(annotated, label, (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        for slot in statuses:
            x, y = slot["x"], slot["y"]
            w, h = slot["width"], slot["height"]
            color = (0, 0, 255) if slot["status"] == "Occupied" else (0, 200, 0)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(annotated, f"{slot['id']} {slot['status']}",
                        (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, 2)

        total = len(statuses)
        vacant_count = total - occupied_count
        cv2.rectangle(annotated, (10, 10), (340, 112), (25, 25, 25), -1)
        cv2.putText(annotated, f"Total slots: {total}", (22, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Occupied: {occupied_count}", (22, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        cv2.putText(annotated, f"Vacant: {vacant_count}", (22, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        summary = {
            "total_slots": total,
            "occupied_slots": occupied_count,
            "vacant_slots": vacant_count,
            "vehicle_detections": len(detections),
        }
        return annotated, statuses, summary
