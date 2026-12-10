
import cv2
from pathlib import Path
from ultralytics import YOLO
from huggingface_hub import hf_hub_download


# ==========================================
# CONFIGURATION
# ==========================================

VIDEO_PATH = "videos/parking.mp4"
OUTPUT_PATH = "outputs/geotrax_test.jpg"

MODEL_REPO = "rfonod/geo-trax"
MODEL_FILE = "geotrax_hbb_yolov8s_1920_v1.pt"

IMAGE_SIZE = 1920
CONFIDENCE = 0.15

# Geo-trax vehicle classes
VEHICLE_CLASSES = {
    0: "car",
    1: "bus",
    2: "truck",
    3: "motorcycle"
}


# ==========================================
# MAIN
# ==========================================

def main():

    Path("outputs").mkdir(exist_ok=True)

    print("\nDownloading/loading Geo-trax model...")

    weights = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE
    )

    model = YOLO(weights)

    print("Geo-trax model loaded successfully!")

    print("\nReading video...")

    cap = cv2.VideoCapture(VIDEO_PATH)

    success, frame = cap.read()

    cap.release()

    if not success:
        raise RuntimeError("Could not read video frame.")

    height, width = frame.shape[:2]

    print(f"Video resolution: {width} x {height}")

    print("\nRunning aerial vehicle detection...")

    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        iou=0.7,
        classes=[0, 1, 2, 3],
        verbose=False
    )

    annotated = frame.copy()

    total_vehicles = 0
    class_counts = {
        name: 0 for name in VEHICLE_CLASSES.values()
    }

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().tolist()
            )

            vehicle_name = VEHICLE_CLASSES.get(
                class_id, "unknown"
            )

            total_vehicles += 1
            class_counts[vehicle_name] += 1

            print(
                f"{vehicle_name} | "
                f"Confidence: {confidence:.3f} | "
                f"Box: ({int(x1)}, {int(y1)}, "
                f"{int(x2)}, {int(y2)})"
            )

            cv2.rectangle(
                annotated,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                3
            )

            label = (
                f"{vehicle_name} "
                f"{confidence:.2f}"
            )

            cv2.putText(
                annotated,
                label,
                (int(x1), max(25, int(y1) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    cv2.imwrite(OUTPUT_PATH, annotated)

    print("\n========== GEOTRAX TEST RESULT ==========")

    print("Total vehicles:", total_vehicles)

    for name, count in class_counts.items():
        print(f"{name}: {count}")

    print("Annotated image:", OUTPUT_PATH)

    print("=========================================")


if __name__ == "__main__":
    main()
