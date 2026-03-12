import socket
import cv2
import pickle
import struct
import numpy as np

PORT = 6000
MAX_PACKET = 60000

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", PORT))

print("Waiting for stream...")

while True:

    # receive frame size
    packed_size, addr = sock.recvfrom(MAX_PACKET)
    if len(packed_size) != 8:
        continue
    frame_size = struct.unpack("Q", packed_size)[0]

    if frame_size > 5000000:
        continue

    data = b""

    while len(data) < frame_size:
        packet, _ = sock.recvfrom(MAX_PACKET)
        data += packet

    try:
        # Decode the raw byte string as a numpy array without unpickling
        frame = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(frame, cv2.IMREAD_COLOR)
        if img is not None:
            cv2.imshow(f"Camera {addr[0]}", img)
    except Exception as e:
        # Ignore corrupted frames due to UDP packet loss
        pass

    if cv2.waitKey(1) == 27:
        break