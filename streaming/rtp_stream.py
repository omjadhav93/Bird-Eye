# ─────────────────────────────────────────────────────────────
# streaming/rtp_stream.py
# Main capture + detection loop.
# All logic lives in control/ and streaming/encoder.py.
# ─────────────────────────────────────────────────────────────

import cv2
print("cv2 imported")
from camera.capture import Camera
print("Camera imported")
from models.detector import ObjectDetector
print("Detector imported")
# from models.face_auth import FaceAuthenticator
from streaming.encoder import RTPEncoder
print("Encoder imported")
from control.brain import compute_control, print_signals
print("Brain imported")
from control.config import (
    FRAME_W, FRAME_H,
    DETECTION_INTERVAL, FACE_INTERVAL,
)

BASE_IP = "10.242.79.189"
PORT    = 6000

cam       = Camera()
print("Camera initialized")
detector  = ObjectDetector()
print("Detector initialized")
# face_auth = FaceAuthenticator()
encoder   = RTPEncoder(BASE_IP, PORT, width=FRAME_W, height=FRAME_H)
print("Encoder initialized")

frame_count      = 0
last_detections  = []
# last_faces       = []

while True:
    frame = cam.get_frame()
    if frame is None:
        continue

    frame = cv2.resize(frame, (FRAME_W, FRAME_H))

    # ── YOLO detection ───────────────────────────────────
    if frame_count % DETECTION_INTERVAL == 0:
        last_detections = detector.detect(frame)

    # ── Face authentication ───────────────────────────────
    # if frame_count % FACE_INTERVAL == 0:
    #     last_faces = face_auth.authenticate(frame)

    # ── 🧠 Bird brain ────────────────────────────────────
    if frame_count % DETECTION_INTERVAL == 0:
        signals = compute_control(last_detections)
        print_signals(signals)
        # TODO: send signals to flight controller
        # send_control_signals(signals)

    frame_count += 1

    # ── Draw YOLO boxes ──────────────────────────────────
    for det in last_detections:
        x1, y1, x2, y2 = det["bbox"]
        label, conf = det["label"], det["confidence"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

    # ── Draw face-auth boxes ─────────────────────────────
    # for face in last_faces:
    #     left, top, right, bottom = face["bbox"]
    #     name  = face["name"]
    #     color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
    #     cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    #     cv2.putText(frame, name,
    #                 (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ── Encode + stream ───────────────────────────────────
    try:
        encoder.write_frame(frame.tobytes())
    except Exception:
        break
