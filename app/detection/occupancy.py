
def calculate_slot_occupancy(
    slots,
    detections,
    threshold=0.15
):

    results = []

    for slot in slots:

        sx = slot["x"]
        sy = slot["y"]
        sw = slot["w"]
        sh = slot["h"]

        slot_area = sw * sh

        occupied = False

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            # Intersection between vehicle and parking slot.
            ix1 = max(sx, x1)
            iy1 = max(sy, y1)

            ix2 = min(sx + sw, x2)
            iy2 = min(sy + sh, y2)

            intersection_width = max(0, ix2 - ix1)
            intersection_height = max(0, iy2 - iy1)

            intersection_area = (
                intersection_width *
                intersection_height
            )

            overlap_ratio = (
                intersection_area / slot_area
                if slot_area > 0 else 0
            )

            # Check whether the vehicle center
            # falls inside the parking slot.
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            center_inside = (
                sx <= center_x <= sx + sw
                and sy <= center_y <= sy + sh
            )

            if (
                overlap_ratio >= threshold
                or center_inside
            ):

                occupied = True
                break

        results.append({

            "slot_id": slot["id"],

            "status": (
                "occupied"
                if occupied
                else "available"
            )

        })

    return results
