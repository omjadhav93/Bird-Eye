import socket
import cv2
from camera.capture import Camera
from models.detector import ObjectDetector
from models.face_auth import FaceAuthenticator

BASE_IP = "10.242.79.57"

PORT = 6000
MAX_DATAGRAM_SIZE = 65000

cam = Camera()
detector = ObjectDetector()
face_auth = FaceAuthenticator()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print(f"Streaming started to {BASE_IP}:{PORT}...")

frame_count = 0
DETECTION_INTERVAL = 5
FACE_INTERVAL = 10

last_detections = []
last_faces = []

while True:
    frame = cam.get_frame()

    if frame is None:
        continue

    frame = cv2.resize(frame, (640, 480))

    # 🔥 YOLO Detection
    if frame_count % DETECTION_INTERVAL == 0:
        last_detections = detector.detect(frame)

    # 🔥 Face Authentication
    if frame_count % FACE_INTERVAL == 0:
        last_faces = face_auth.authenticate(frame)

    frame_count += 1

    # 🔥 Draw YOLO detections
    for det in last_detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        conf = det["confidence"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255,255,0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255,255,0),
                    2)

    # 🔥 Draw Face Auth
    for face in last_faces:
        left, top, right, bottom = face["bbox"]
        name = face["name"]

        color = (0,255,0) if name != "Unknown" else (0,0,255)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name,
                    (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2)

    # Encode and send
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    data = buffer.tobytes()

    if len(data) <= MAX_DATAGRAM_SIZE:
        try:
            sock.sendto(data, (BASE_IP, PORT))
        except Exception as e:
            print(f"UDP send error: {e}")
    else:
        print(f"Frame dropped: too large ({len(data)} bytes)")