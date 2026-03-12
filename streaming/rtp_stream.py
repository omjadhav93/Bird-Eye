import socket
import cv2
import pickle
import struct
from camera.capture import Camera

BASE_IP = "192.168.1.10"   # CHANGE to base laptop IP
PORT = 6000

# UDP has a safe theoretical max of ~65kb per packet, dropping larger frames prevents WinError 10040
MAX_DATAGRAM_SIZE = 65000

cam = Camera()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print(f"Streaming started to {BASE_IP}:{PORT}...")

while True:
    frame = cam.get_frame()

    if frame is None:
        continue

    # resize and compress frame to reduce bandwidth and fix lag
    frame = cv2.resize(frame, (640, 480))
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])

    data = buffer.tobytes()

    # Send frame as a single datagram if it fits
    if len(data) <= MAX_DATAGRAM_SIZE:
        try:
            sock.sendto(data, (BASE_IP, PORT))
        except Exception as e:
            print(f"UDP send error: {e}")
    else:
        print(f"Frame dropped: too large ({len(data)} bytes)")