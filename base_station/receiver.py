import socket
import cv2
import struct
import numpy as np
import json  # ADD THIS
import subprocess
import threading
import os
import imageio_ffmpeg
from Crypto.Cipher import AES

# ── Import shared key (BUG FIX #4) ───────────────────────────
# KEY is now defined in ONE place. See streaming/keys.py.
# Previously the key was duplicated here and in encoder.py —
# changing it in one place had no effect, making encryption appear broken.
from base_station.keys import AES_KEY

PORT             = 6000
TELEMETRY_PORT = 7001
last_state = "UNKNOWN"
MAX_DATAGRAM_SIZE = 65536

# BUG FIX #5: frame size must match encoder's width×height.
# Hardcoding 640×480 here is fine only if you never change config.py.
# Import from the shared config so it stays in sync automatically.
from control.config import FRAME_W, FRAME_H
FRAME_SIZE = FRAME_W * FRAME_H * 3


def decrypt_chunk(data: bytes) -> bytes:
    """AES-256-GCM decrypt.  Layout: [nonce 12B][tag 16B][ciphertext]
    
    BUG FIX #1: replaced AES-CBC with AES-GCM.
    CBC provides confidentiality only — an attacker can flip bits in the
    ciphertext to predictably corrupt the plaintext (bit-flip / padding
    oracle attacks).  GCM adds a 128-bit authentication tag, so any
    tampered packet raises InvalidTag and is dropped before FFmpeg sees it.
    """
    if len(data) < 28:          # 12 nonce + 16 tag minimum
        raise ValueError("GCM packet too short")
    nonce      = data[:12]
    tag        = data[12:28]
    ciphertext = data[28:]
    cipher = AES.new(AES_KEY, AES.MODE_GCM, nonce=nonce)
    return cipher.decrypt_and_verify(ciphertext, tag)   # raises on tamper


class VideoSession:
    def __init__(self, ident: str):
        self.ident            = ident
        self.expected_seq_num = 0
        self.buffer: dict     = {}
        self.max_buffer_size  = 50
        self.latest_frame     = None

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self.ffmpeg = subprocess.Popen([
            ffmpeg_exe,
            '-i', 'pipe:0',
            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            'pipe:1'
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
           stderr=subprocess.DEVNULL)

        self.capture_thread = threading.Thread(
            target=self.capture_loop, daemon=True)
        self.capture_thread.start()

    def capture_loop(self) -> None:
        while True:
            raw_frame = self.ffmpeg.stdout.read(FRAME_SIZE)  # BUG FIX #5
            if len(raw_frame) < FRAME_SIZE:
                break
            try:
                frame = np.frombuffer(raw_frame, np.uint8).reshape(
                    (FRAME_H, FRAME_W, 3))                   # BUG FIX #5
                self.latest_frame = frame
            except Exception:
                pass

    def process_packet(self, seq_num: int, decrypted_chunk: bytes) -> None:
        if seq_num < self.expected_seq_num:
            return

        self.buffer[seq_num] = decrypted_chunk

        # BUG FIX #2: buffer overflow recovery must ADVANCE past the gap,
        # not rewind to the lowest key.
        # Old code:  self.expected_seq_num = min(self.buffer.keys())
        #   → rewound to an old packet, replaying stale data forever.
        # Fix: skip to max+1 so the stream moves forward.
        if len(self.buffer) > self.max_buffer_size:
            self.expected_seq_num = max(self.buffer.keys()) + 1
            self.buffer.clear()    # discard the stale backlog entirely
            print(f"[{self.ident}] Buffer overflow — skipped to seq {self.expected_seq_num}")
            return

        while self.expected_seq_num in self.buffer:
            chunk = self.buffer.pop(self.expected_seq_num)
            try:
                self.ffmpeg.stdin.write(chunk)
                self.ffmpeg.stdin.flush()
            except Exception:
                pass
            self.expected_seq_num += 1


# ── Session registry ──────────────────────────────────────────
sessions: dict       = {}
sessions_lock        = threading.Lock()


def network_loop() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", PORT))
    print(f"[Base Station] Listening for encrypted streams on UDP :{PORT} …")

    first_packet = True

    while True:
        try:
            packet, addr = sock.recvfrom(MAX_DATAGRAM_SIZE)

            if first_packet:
                print(f"[NET] First packet from {addr} — network OK.")
                first_packet = False

            # BUG FIX #3: use only the sender IP, not IP:source-port.
            #
            # Old code:  ident = f"{addr[0]}:{addr[1]}"
            #   The source port is an ephemeral OS-assigned port that changes
            #   every time the sender restarts.  This caused:
            #     a) A new VideoSession (+ FFmpeg process) to be spawned on
            #        every restart → unbounded process / memory leak.
            #     b) The old dead session windows kept showing stale frames.
            #
            # Fix: key sessions by IP only.  If you need to support multiple
            # genuine senders from the same machine, use a fixed logical ID
            # embedded in the packet header instead.
            ident = addr[0]

            # Minimum: 8B seq_num + 12B nonce + 16B tag = 36 bytes
            if len(packet) < 38:
                print(f"[NET] Dropped short packet from {ident} ({len(packet)}B)")
                continue

            sender_id, seq_num = struct.unpack('!HQ', packet[:10])
            encrypted_data = packet[10:]
            
            ident = f"Bird-{sender_id}"

            try:
                decrypted = decrypt_chunk(encrypted_data)
            except Exception as e:
                print(f"[NET] Decryption/auth failure from {ident} seq={seq_num}: {e}")
                continue

            with sessions_lock:
                if ident not in sessions:
                    print(f"[{ident}] New stream authenticated — starting decoder.")
                    sessions[ident] = VideoSession(ident)
                sessions[ident].process_packet(seq_num, decrypted)

        except Exception as e:
            print(f"[NET FATAL] {e}")




def telemetry_loop():
    global last_state

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", TELEMETRY_PORT))

    print("[Telemetry] Listening on port 7001")

    while True:
        try:
            data, _ = sock.recvfrom(4096)
            msg = json.loads(data.decode())

            last_state = msg.get("state", "UNKNOWN")

            print(f"[TELEMETRY] State={last_state}")

        except Exception as e:
            print("[Telemetry Error]", e)

net_thread = threading.Thread(target=network_loop, daemon=True)
net_thread.start()


telemetry_thread = threading.Thread(target=telemetry_loop, daemon=True)
telemetry_thread.start()


print("[Base Station] GUI engine started. Press ESC to quit.")
while True:
    try:
        with sessions_lock:
            for ident, session in sessions.items():
                if session.latest_frame is not None:
                    frame = session.latest_frame.copy()

                    cv2.putText(frame, f"State: {last_state}",
                                (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 255, 0), 2)

                    cv2.imshow(f"Bird Camera — {ident}", frame)

        if cv2.waitKey(1) == 27:
            os._exit(0)
    except KeyboardInterrupt:
        break