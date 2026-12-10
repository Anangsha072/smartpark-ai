
import json
from pathlib import Path


def load_slots(file_path, frame_width=None, frame_height=None):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Parking slot file not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        slots = data
        saved_width = None
        saved_height = None
    elif isinstance(data, dict):
        slots = data.get("slots", [])
        saved_width = data.get("image_width")
        saved_height = data.get("image_height")
    else:
        raise ValueError("Invalid slots.json format.")

    if not slots:
        raise ValueError(
            "No parking slots found. Run mark_slots.py first."
        )

    validated = []

    for index, slot in enumerate(slots):
        x = int(slot["x"])
        y = int(slot["y"])
        w = int(slot["w"])
        h = int(slot["h"])

        if w <= 0 or h <= 0 or x < 0 or y < 0:
            raise ValueError(f"Invalid coordinates for slot {index + 1}")

        validated.append({
            "id": str(slot.get("id", index + 1)),
            "x": x,
            "y": y,
            "w": w,
            "h": h
        })

    if frame_width is not None and frame_height is not None:
        if saved_width and saved_height:
            if saved_width != frame_width or saved_height != frame_height:
                scale_x = frame_width / saved_width
                scale_y = frame_height / saved_height

                for slot in validated:
                    slot["x"] = round(slot["x"] * scale_x)
                    slot["y"] = round(slot["y"] * scale_y)
                    slot["w"] = round(slot["w"] * scale_x)
                    slot["h"] = round(slot["h"] * scale_y)

        for slot in validated:
            if (
                slot["x"] + slot["w"] > frame_width
                or slot["y"] + slot["h"] > frame_height
            ):
                raise ValueError(
                    f"Slot {slot['id']} falls outside the video frame. "
                    "Check the slot coordinates and video resolution."
                )

    return validated

