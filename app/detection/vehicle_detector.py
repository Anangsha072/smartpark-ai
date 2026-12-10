
from ultralytics import YOLO
from huggingface_hub import hf_hub_download


class VehicleDetector:
    """
    Geo-trax YOLOv8s aerial vehicle detector.

    Detects vehicles in top-down and high-altitude parking footage.
    Returns bounding boxes in original frame coordinates.
    """

    MODEL_REPO = "rfonod/geo-trax"
    MODEL_FILE = "geotrax_hbb_yolov8s_1920_v1.pt"

    VEHICLE_CLASSES = {
        0: "car",
        1: "bus",
        2: "truck",
        3: "motorcycle"
    }

    def __init__(
        self,
        model_name=None,
        confidence=0.15,
        image_size=1920,
        tile_size=None,
        tile_overlap=None
    ):
        self.confidence = confidence
        self.image_size = image_size

        print("Downloading/loading Geo-trax YOLOv8s model...")

        model_path = hf_hub_download(
            repo_id=self.MODEL_REPO,
            filename=self.MODEL_FILE
        )

        self.model = YOLO(model_path)

        print("Geo-trax model loaded successfully!")

    def detect(self, frame):
        """
        Detect vehicles in one video frame.

        Returns:
            List of dictionaries containing:
            bbox, confidence, class_id, class_name
        """

        results = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence,
            classes=list(self.VEHICLE_CLASSES.keys()),
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0].item())

                confidence = float(
                    box.conf[0].item()
                )

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().tolist()
                )

                detections.append({
                    "bbox": [
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2)
                    ],
                    "confidence": confidence,
                    "class_id": class_id,
                    "class_name": self.VEHICLE_CLASSES[class_id]
                })

        return detections
