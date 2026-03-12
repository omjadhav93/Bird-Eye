import socket
import cv2
import pickle
import struct
from camera.capture import Camera

BASE_IP = "192.168.50.100"   # base station
PORT = 6000

cam = Camera()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

while True:

    frame = cam.get_frame()

    if frame is None:
        continue

    # compress frame
    _, buffer = cv2.imencode('.jpg', frame)

    data = pickle.dumps(buffer)

    # packet size header
    message = struct.pack("Q", len(data)) + data

    sock.sendto(message, (BASE_IP, PORT))