
import cv2
import json
import argparse
from pathlib import Path

slots = []
drawing = False
start_x = start_y = 0
current_rect = None

scale_x = 1.0
scale_y = 1.0


def mouse_callback(event, x, y, flags, param):
    global drawing, start_x, start_y, current_rect

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_x, start_y = x, y
        current_rect = None

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        current_rect = (
            min(start_x, x),
            min(start_y, y),
            max(start_x, x),
            max(start_y, y)
        )

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

        x1, y1 = sorted([start_x, x])
        y1, y2 = sorted([start_y, y])

        if abs(x - start_x) < 5 or abs(y - start_y) < 5:
            return

        slots.append({
            "id": str(len(slots) + 1),
            "x": round(x1 / scale_x),
            "y": round(y1 / scale_y),
            "w": round((x2 := max(start_x, x) - min(start_x, x)) / scale_x),
            "h": round((y2 - min(start_y, y)) / scale_y)
        })


def main(video_path):
    global scale_x, scale_y, current_rect, slots

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError("Cannot read first video frame.")

    height, width = frame.shape[:2]

    config_path = Path("parking_configs/slots.json")

    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            slots = data.get("slots", [])

            if (
                data.get("image_width") != width
                or data.get("image_height") != height
            ):
                raise ValueError(
                    "Existing slot coordinates have a different "
                    "resolution. Cannot safely combine them."
                )

    # Continue IDs after the existing slots.
    for index, slot in enumerate(slots):
        slot["id"] = str(index + 1)

    preview_width = min(1400, width)
    preview_height = round(height * preview_width / width)

    scale_x = preview_width / width
    scale_y = preview_height / height

    preview = cv2.resize(
        frame, (preview_width, preview_height)
    )

    window = "Add Remaining Parking Slots"

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, mouse_callback)

    print("\nExisting slots:", len(slots))
    print("Draw rectangles around the remaining occupied spaces.")
    print("U = Undo last slot | S = Save | Q = Quit")

    while True:
        display = preview.copy()

        for slot in slots:
            x1 = round(slot["x"] * scale_x)
            y1 = round(slot["y"] * scale_y)
            x2 = round((slot["x"] + slot["w"]) * scale_x)
            y2 = round((slot["y"] + slot["h"]) * scale_y)

            cv2.rectangle(
                display, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                display, slot["id"],
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (0, 255, 255), 1
            )

        if current_rect:
            cv2.rectangle(
                display,
                current_rect[:2],
                current_rect[2:],
                (255, 0, 0), 2
            )

        cv2.putText(
            display,
            f"Total marked: {len(slots)} | U: Undo | S: Save | Q: Quit",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 255), 2
        )

        cv2.imshow(window, display)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("u"):
            if slots:
                slots.pop()
                print("Last slot removed.")

        elif key == ord("s"):
            if not slots:
                print("No slots marked.")
                continue

            data = {
                "image_width": width,
                "image_height": height,
                "slots": slots
            }

            with config_path.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=4)

            print("Saved total slots:", len(slots))
            break

        elif key == ord("q"):
            print("Exited without saving.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        default="videos/parking.mp4"
    )
    args = parser.parse_args()

    main(args.video)

    main(args.video)
