import socket
import cv2
import struct
import numpy as np
import subprocess
import threading
import os
import imageio_ffmpeg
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

class VideoSession:
    def __init__(self, ident):
        self.ident = ident
        self.expected_seq_num = 0
        self.buffer = {}
        self.max_buffer_size = 50
        self.latest_frame = None
        
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        
        # Spawn an isolated FFmpeg process for this specific stream
        self.ffmpeg = subprocess.Popen([
            ffmpeg_exe,
            '-i', 'pipe:0',
            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            'pipe:1'
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        
        # Thread to read decrypted frames specifically for this identifier
        self.capture_thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.capture_thread.start()

    def capture_loop(self):
        frame_size = 640 * 480 * 3
        while True:
            raw_frame = self.ffmpeg.stdout.read(frame_size)
            if len(raw_frame) < frame_size:
                break
            
            try:
                # Update the latest frame dynamically
                frame = np.frombuffer(raw_frame, np.uint8).reshape((480, 640, 3))
                self.latest_frame = frame
            except Exception as e:
                pass

    def process_packet(self, seq_num, decrypted_chunk):
        # Ignore out-of-order late packets
        if seq_num < self.expected_seq_num:
            return
            
        self.buffer[seq_num] = decrypted_chunk
        
        # Mitigate buffer bloat if packets dropped
        if len(self.buffer) > self.max_buffer_size:
            self.expected_seq_num = min(self.buffer.keys())
            
        # Deliver in-order chunks to FFmpeg
        while self.expected_seq_num in self.buffer:
            chunk = self.buffer.pop(self.expected_seq_num)
            try:
                self.ffmpeg.stdin.write(chunk)
                self.ffmpeg.stdin.flush()
            except Exception:
                pass
            self.expected_seq_num += 1

# Dictionary to hold the state of all unique sender streams
sessions = {}
sessions_lock = threading.Lock()

def network_loop():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", PORT))
    print(f"Waiting for multi-streams on UDP port {PORT}...")
    
    first_packet = True
    
    while True:
        try:
            packet, addr = sock.recvfrom(MAX_DATAGRAM_SIZE)
            
            if first_packet:
                print(f"[DEBUG] Received physical UDP packet from {addr}! Network connectivity is working!")
                first_packet = False
            
            # Use both IP and Source Port to distinguish restarting clients correctly
            ident = f"{addr[0]}:{addr[1]}"
            
            # Minimum size: 8 bytes (seq_num) + 16 bytes (IV)
            if len(packet) < 24:
                print(f"[DEBUG] Dropped packet from {ident} because length is < 24 ({len(packet)})")
                continue
                
            seq_num = struct.unpack('!Q', packet[:8])[0]
            encrypted_data = packet[8:]
            
            try:
                decrypted = decrypt_chunk(encrypted_data)
            except Exception as e:
                # print(f"[DEBUG] Decryption error from {ident}: {e}")
                continue
                
            # Register a new session for brand new incoming streams
            with sessions_lock:
                if ident not in sessions:
                    print(f"[{ident}] New encrypted stream verified! Starting dedicated decoder...")
                    sessions[ident] = VideoSession(ident)
                    
                # Process the packet inside its isolated session state
                sessions[ident].process_packet(seq_num, decrypted)

        except Exception as e:
            print(f"[FATAL NETWORK LOOP ERROR] {e}")

# Start the dedicated Network thread
net_thread = threading.Thread(target=network_loop, daemon=True)
net_thread.start()

# --- MAIN THREAD (Crucial for Windows OpenCV GUI Engine) ---
print("[Base Station] Video GUI Engine Started.")
while True:
    try:
        with sessions_lock:
            for ident, session in sessions.items():
                if session.latest_frame is not None:
                    # Dynamically spawn a window for this ID
                    cv2.imshow(f"Bird Camera - {ident}", session.latest_frame)
                    
        # Required for OpenCV to update its windows and capture keyboard input
        if cv2.waitKey(1) == 27: # Press ESC to exit
            os._exit(0)
    except KeyboardInterrupt:
        break