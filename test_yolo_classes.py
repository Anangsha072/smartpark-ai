
import cv2
from collections import Counter
from ultralytics import YOLO

VIDEO_PATH = "videos/parking.mp4"

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(VIDEO_PATH)
success, frame = cap.read()
cap.release()

if not success:
    raise RuntimeError("Could not read video.")

height, width = frame.shape[:2]

tile_size = 1280
overlap = 0.20
step = int(tile_size * (1 - overlap))

class_counts = Counter()
class_confidences = {}

x_positions = list(range(0, max(1, width - tile_size + 1), step))
y_positions = list(range(0, max(1, height - tile_size + 1), step))

if not x_positions or x_positions[-1] != max(0, width - tile_size):
    x_positions.append(max(0, width - tile_size))

if not y_positions or y_positions[-1] != max(0, height - tile_size):
    y_positions.append(max(0, height - tile_size))

for y in y_positions:
    for x in x_positions:

        tile = frame[
            y:min(y + tile_size, height),
            x:min(x + tile_size, width)
        ]

        results = model.predict(
            tile,
            imgsz=1280,
            conf=0.01,
            verbose=False
        )

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                class_counts[class_id] += 1
                class_confidences.setdefault(class_id, []).append(confidence)

print("\n========== YOLO CLASS ANALYSIS ==========")

for class_id, count in class_counts.most_common():
    name = model.names[class_id]
    avg_conf = sum(class_confidences[class_id]) / count

    print(
        f"Class ID: {class_id:2} | "
        f"Name: {name:15} | "
        f"Count: {count:4} | "
        f"Average confidence: {avg_conf:.3f}"
    )

print("=========================================")
