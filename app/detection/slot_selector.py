import cv2
import json
from pathlib import Path


class ParkingSlotSelector:
    """Draw rectangular parking slots on a reference image and save their coordinates."""

    def __init__(self, image_path, output_path):
        self.image_path = Path(image_path)
        self.output_path = Path(output_path)

        self.image = cv2.imread(str(self.image_path))
        if self.image is None:
            raise FileNotFoundError(f"Could not read image: {self.image_path}")

        self.image_height, self.image_width = self.image.shape[:2]
        self.slots = []
        self.drag_start = None
        self.drag_end = None
        self.drawing = False

        # Fit the preview to a reasonable screen size, while storing original-image coordinates.
        max_width, max_height = 1500, 850
        self.scale = min(max_width / self.image_width, max_height / self.image_height, 1.0)
        self.display_width = int(self.image_width * self.scale)
        self.display_height = int(self.image_height * self.scale)
        self.window_name = "SmartPark AI - Select Parking Slots"

    def _display_to_original(self, x, y):
        return int(x / self.scale), int(y / self.scale)

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
            self.drag_end = (x, y)
            self.drawing = True

        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.drag_end = (x, y)

        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drag_end = (x, y)
            self.drawing = False

            x1, y1 = self._display_to_original(*self.drag_start)
            x2, y2 = self._display_to_original(*self.drag_end)

            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))
            width, height = right - left, bottom - top

            if width < 5 or height < 5:
                print("Selection too small; ignored.")
                return

            slot_id = f"P{len(self.slots) + 1:02d}"
            slot = {
                "id": slot_id,
                "x": left,
                "y": top,
                "width": width,
                "height": height,
            }
            self.slots.append(slot)
            print(f"Added parking slot: {slot}")

    def _render(self):
        preview = cv2.resize(
            self.image,
            (self.display_width, self.display_height),
            interpolation=cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR,
        )

        for slot in self.slots:
            x = int(slot["x"] * self.scale)
            y = int(slot["y"] * self.scale)
            w = int(slot["width"] * self.scale)
            h = int(slot["height"] * self.scale)
            cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(preview, slot["id"], (x, max(18, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        if self.drawing and self.drag_start and self.drag_end:
            cv2.rectangle(preview, self.drag_start, self.drag_end, (255, 0, 0), 2)

        cv2.putText(preview, f"Slots: {len(self.slots)} | S Save | U Undo | R Reset | Q Quit",
                    (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        return preview

    def save(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "slots": self.slots,
        }
        with open(self.output_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4)
        print(f"Saved {len(self.slots)} slots to: {self.output_path}")

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        print("\\nDrag to draw each parking slot.")
        print("S = Save | U = Undo | R = Reset | Q = Quit")

        while True:
            cv2.imshow(self.window_name, self._render())
            key = cv2.waitKey(20) & 0xFF

            if key == ord("s"):
                self.save()
            elif key == ord("u"):
                if self.slots:
                    removed = self.slots.pop()
                    print(f"Removed {removed['id']}")
            elif key == ord("r"):
                self.slots.clear()
                print("All selections cleared.")
            elif key == ord("q"):
                break

        cv2.destroyAllWindows()
        return len(self.slots)
