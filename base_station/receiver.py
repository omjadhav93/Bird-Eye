import socket
import cv2
import struct
import numpy as np
import subprocess
import threading
from Crypto.Cipher import AES
from Crypto.Util.Padding import unpad

PORT = 6000
MAX_DATAGRAM_SIZE = 65536

KEY = b'12345678901234567890123456789012'

def decrypt_chunk(data):
    iv = data[:16]
    encrypted = data[16:]
    cipher = AES.new(KEY, AES.MODE_CBC, iv)
    return unpad(cipher.decrypt(encrypted), AES.block_size)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", PORT))

print(f"Waiting for stream on port {PORT}...")

ffmpeg = subprocess.Popen([
    'ffmpeg',
    '-i', 'pipe:0',
    '-f', 'rawvideo',
    '-pix_fmt', 'bgr24',
    'pipe:1'
], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

def display_frames():
    frame_size = 640 * 480 * 3
    while True:
        raw_frame = ffmpeg.stdout.read(frame_size)
        if len(raw_frame) < frame_size:
            break
        
        try:
            frame = np.frombuffer(raw_frame, np.uint8).reshape((480, 640, 3))
            cv2.imshow("Stream", frame)
            if cv2.waitKey(1) == 27:
                import os
                os._exit(0)
        except Exception as e:
            print(f"Display error: {e}")

display_thread = threading.Thread(target=display_frames, daemon=True)
display_thread.start()

buffer = {}
expected_seq_num = 0
MAX_BUFFER_SIZE = 50

while True:
    try:
        packet, addr = sock.recvfrom(MAX_DATAGRAM_SIZE)
        
        # Minimum size: 8 bytes (seq_num) + 16 bytes (IV)
        if len(packet) < 24:
            continue
            
        seq_num = struct.unpack('!Q', packet[:8])[0]
        encrypted_data = packet[8:]
        
        try:
            decrypted = decrypt_chunk(encrypted_data)
        except Exception as e:
            # Ignore decryption errors (wrong padding/corrupted data)
            continue
        
        # Ignore out-of-order late packets
        if seq_num < expected_seq_num:
            continue
            
        buffer[seq_num] = decrypted
        
        # Mitigate buffer bloat if packets dropped
        if len(buffer) > MAX_BUFFER_SIZE:
            expected_seq_num = min(buffer.keys())
            
        # Deliver in-order chunks to FFmpeg
        while expected_seq_num in buffer:
            chunk = buffer.pop(expected_seq_num)
            try:
                ffmpeg.stdin.write(chunk)
                ffmpeg.stdin.flush()
            except Exception as e:
                pass
            expected_seq_num += 1

    except Exception as e:
        pass