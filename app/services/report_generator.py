import csv
from pathlib import Path


class ParkingReportWriter:
    """Writes one row per slot for every processed frame."""

    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.csv_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow([
            "frame_number", "timestamp_seconds", "slot_id", "status",
            "total_slots", "occupied_slots", "vacant_slots", "vehicle_detections"
        ])

    def write_frame(self, frame_number, timestamp, statuses, summary):
        for slot in statuses:
            self.writer.writerow([
                frame_number, f"{timestamp:.3f}", slot["id"], slot["status"],
                summary["total_slots"], summary["occupied_slots"],
                summary["vacant_slots"], summary["vehicle_detections"]
            ])

    def close(self):
        if self.file and not self.file.closed:
            self.file.close()
