from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model(frame, verbose=False)[0]

        detections = []

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = results.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detections.append({
                "label": name,
                "confidence": conf,
                "bbox": (x1, y1, x2, y2)
            })

        return detections