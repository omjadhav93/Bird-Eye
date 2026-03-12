import socket
import cv2
import pickle
import struct
import numpy as np

PORT = 6000
MAX_DATAGRAM_SIZE = 65536

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", PORT))

print(f"Waiting for stream on port {PORT}...")

while True:
    try:
        # Receive an entire JPEG frame in one datagram
        packet, addr = sock.recvfrom(MAX_DATAGRAM_SIZE)
        
        # Decode the raw byte string as a numpy array
        frame = np.frombuffer(packet, dtype=np.uint8)
        img = cv2.imdecode(frame, cv2.IMREAD_COLOR)
        
        if img is not None:
            cv2.imshow(f"Camera {addr[0]}", img)
            
    except Exception as e:
        # Ignore corrupted frames or socket errors
        pass

    if cv2.waitKey(1) == 27:
        break