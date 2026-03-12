import socket
import cv2
import pickle
import struct
from camera.capture import Camera

BASE_IP = "192.168.1.10"   # CHANGE to base laptop IP
PORT = 6000

MAX_PACKET = 4096

cam = Camera()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print("Streaming started...")

while True:

    frame = cam.get_frame()

    if frame is None:
        continue

    # resize and compress frame to reduce bandwidth and fix lag
    frame = cv2.resize(frame, (640, 480))
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])

    data = buffer.tobytes()

    size = len(data)

    # send frame size first
    sock.sendto(struct.pack("Q", size), (BASE_IP, PORT))

    # send frame in chunks
    for i in range(0, size, MAX_PACKET):
        chunk = data[i:i + MAX_PACKET]
        sock.sendto(chunk, (BASE_IP, PORT))