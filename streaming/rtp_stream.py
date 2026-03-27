import socket
import cv2
import subprocess
import struct
import threading
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from Crypto.Util.Padding import pad
from camera.capture import Camera
from models.detector import ObjectDetector
from models.face_auth import FaceAuthenticator

BASE_IP = "10.242.79.189"
PORT = 6000

KEY = b'12345678901234567890123456789012'  # 32 bytes (AES-256)

def encrypt_chunk(data):
    iv = get_random_bytes(16)
    cipher = AES.new(KEY, AES.MODE_CBC, iv)
    encrypted = cipher.encrypt(pad(data, AES.block_size))
    return iv + encrypted

cam = Camera()
detector = ObjectDetector()
face_auth = FaceAuthenticator()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print(f"Streaming started to {BASE_IP}:{PORT}...")

ffmpeg = subprocess.Popen([
    'ffmpeg',
    '-f', 'rawvideo',
    '-pix_fmt', 'bgr24',
    '-s', '640x480',
    '-r', '20',
    '-i', '-',
    '-an',
    '-c:v', 'libx264',
    '-preset', 'ultrafast',
    '-tune', 'zerolatency',
    '-f', 'mpegts',
    'pipe:1'
], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

seq_num = 0

def read_and_send():
    global seq_num
    while True:
        encoded_data = ffmpeg.stdout.read(1024)
        if not encoded_data:
            break
            
        encrypted_data = encrypt_chunk(encoded_data)
        
        # Prepend sequence number for chunk ordering (8 bytes)
        packet = struct.pack('!Q', seq_num) + encrypted_data
        
        try:
            sock.sendto(packet, (BASE_IP, PORT))
        except Exception as e:
            print(f"UDP send error: {e}")
            
        seq_num += 1

# Start reading from FFmpeg stdout in a separate thread so it doesn't block capture
sender_thread = threading.Thread(target=read_and_send, daemon=True)
sender_thread.start()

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
