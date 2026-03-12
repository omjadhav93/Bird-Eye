import socket
import cv2
import pickle
import struct

PORT = 6000
MAX_PACKET = 60000

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", PORT))

print("Waiting for stream...")

while True:

    # receive frame size
    packed_size, addr = sock.recvfrom(8)
    frame_size = struct.unpack("Q", packed_size)[0]

    data = b""

    while len(data) < frame_size:
        packet, _ = sock.recvfrom(MAX_PACKET)
        data += packet

    frame = pickle.loads(data)

    img = cv2.imdecode(frame, cv2.IMREAD_COLOR)

    cv2.imshow(f"Camera {addr[0]}", img)

    if cv2.waitKey(1) == 27:
        break