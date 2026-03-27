import socket
import cv2
from camera.capture import Camera
from models.detector import ObjectDetector

BASE_IP = "10.242.79.57"
PORT = 6000

MAX_DATAGRAM_SIZE = 65000

cam = Camera()
detector = ObjectDetector()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print(f"Streaming started to {BASE_IP}:{PORT}...")

frame_count = 0
DETECTION_INTERVAL = 5  # run detection every 5 frames
last_detections = []

while True:
    frame = cam.get_frame()

    if frame is None:
        continue

    frame = cv2.resize(frame, (640, 480))

    # 🔥 Detection Logic (optimized)
    if frame_count % DETECTION_INTERVAL == 0:
        last_detections = detector.detect(frame)

    frame_count += 1

    # 🔥 Draw bounding boxes
    for det in last_detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        conf = det["confidence"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0,255,0),
                    2)

    # Encode
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    data = buffer.tobytes()

    if len(data) <= MAX_DATAGRAM_SIZE:
        try:
            sock.sendto(data, (BASE_IP, PORT))
        except Exception as e:
            print(f"UDP send error: {e}")
    else:
        print(f"Frame dropped: too large ({len(data)} bytes)")