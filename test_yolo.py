
import cv2
from ultralytics import YOLO
from pathlib import Path


# -----------------------------
# CONFIGURATION
# -----------------------------

VIDEO_PATH = "videos/parking.mp4"
OUTPUT_PATH = "outputs/yolo_diagnostic.jpg"

MODEL_NAME = "yolo11n.pt"

CONFIDENCE = 0.01
IMAGE_SIZE = 1280
TILE_SIZE = 1280
OVERLAP = 0.20

# COCO vehicle classes
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


# -----------------------------
# GENERATE TILE POSITIONS
# -----------------------------

def get_positions(length, tile_size, step):

    if length <= tile_size:
        return [0]

    positions = list(range(0, length - tile_size + 1, step))

    last_position = length - tile_size

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


# -----------------------------
# MAIN
# -----------------------------

def main():

    Path("outputs").mkdir(exist_ok=True)

    print("Loading YOLO model...")

    model = YOLO(MODEL_NAME)

    cap = cv2.VideoCapture(VIDEO_PATH)

    success, frame = cap.read()

    cap.release()

    if not success:
        raise RuntimeError("Could not read video frame.")

    height, width = frame.shape[:2]

    print(f"\nVideo resolution: {width} x {height}")

    print("\nRunning YOLO detection...")

    step = int(TILE_SIZE * (1 - OVERLAP))

    x_positions = get_positions(width, TILE_SIZE, step)
    y_positions = get_positions(height, TILE_SIZE, step)

    print(f"Horizontal tiles: {len(x_positions)}")
    print(f"Vertical tiles: {len(y_positions)}")

    annotated = frame.copy()

    total_detections = 0
    vehicle_detections = 0

    for y in y_positions:

        for x in x_positions:

            tile = frame[
                y:min(y + TILE_SIZE, height),
                x:min(x + TILE_SIZE, width)
            ]

            if tile.size == 0:
                continue

            results = model.predict(
                source=tile,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                verbose=False
            )

            for result in results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    name = model.names[class_id]

                    bx1, by1, bx2, by2 = (
                        box.xyxy[0].cpu().tolist()
                    )

                    # Convert tile coordinates
                    # to original frame coordinates

                    bx1 += x
                    bx2 += x
                    by1 += y
                    by2 += y

                    total_detections += 1

                    print(
                        f"Detected: {name} | "
                        f"Confidence: {confidence:.3f}"
                    )

                    if class_id in VEHICLE_CLASSES:

                        vehicle_detections += 1

                        color = (0, 255, 0)

                        label = (
                            f"{VEHICLE_CLASSES[class_id]} "
                            f"{confidence:.2f}"
                        )

                    else:

                        color = (255, 0, 0)
                        label = f"{name} {confidence:.2f}"

                    cv2.rectangle(
                        annotated,
                        (int(bx1), int(by1)),
                        (int(bx2), int(by2)),
                        color,
                        3
                    )

                    cv2.putText(
                        annotated,
                        label,
                        (int(bx1), max(25, int(by1) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2
                    )

    cv2.imwrite(OUTPUT_PATH, annotated)

    print("\n========== YOLO DIAGNOSTIC RESULT ==========")

    print("Total detections:", total_detections)
    print("Vehicle detections:", vehicle_detections)

    print("Annotated image:", OUTPUT_PATH)

    print("============================================")


if __name__ == "__main__":
    main()
