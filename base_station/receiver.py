import socket
import cv2
import pickle
import struct

PORT = 6000

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", PORT))

print("Waiting for stream...")

while True:

    data, addr = sock.recvfrom(65535)

    size = struct.unpack("Q", data[:8])[0]
    frame_data = data[8:]

    frame = pickle.loads(frame_data)

    img = cv2.imdecode(frame, cv2.IMREAD_COLOR)

    cv2.imshow(f"Camera {addr[0]}", img)

    if cv2.waitKey(1) == 27:
        break