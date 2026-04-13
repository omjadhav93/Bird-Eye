import asyncio
import base64
import json
import socket
import cv2
import struct
import numpy as np
import subprocess
import threading
import time
import imageio_ffmpeg
import websockets
from Crypto.Cipher import AES

from base_station.backend.keys import AES_KEY
from control.config import FRAME_W, FRAME_H

UDP_PORT = 6000
MAX_DATAGRAM_SIZE = 65536
FRAME_SIZE = FRAME_W * FRAME_H * 3
WS_HOST = "127.0.0.1"
WS_PORT = 8765
WS_PATH = "/ws/live"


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
        self.max_buffer_size  = 200    # raised: 50 was too small for 32KB chunks at 20fps
        self.latest_frame     = None
        self.frame_index      = 0

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self.ffmpeg = subprocess.Popen([
            ffmpeg_exe,
            # Explicitly declare the container format so FFmpeg does not
            # probe/guess mid-stream — probing on a live pipe can consume
            # several seconds of data before decoding begins, effectively
            # stalling the first frames and causing an initial burst of
            # buffer overflows on the sender side.
            '-f', 'mpegts',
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
                self.frame_index += 1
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
connected_clients = set()


def network_loop() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    print(f"[Base Station] Listening for encrypted streams on UDP :{UDP_PORT} …")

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
            # Minimum: 8B seq_num + 12B nonce + 16B tag = 36 bytes
            if len(packet) < 38:
                print(f"[NET] Dropped short packet from {addr[0]} ({len(packet)}B)")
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


async def websocket_handler(websocket) -> None:
    path = getattr(getattr(websocket, "request", None), "path", "")
    if path != WS_PATH:
        await websocket.close(code=1008, reason="Unsupported websocket path")
        return

    connected_clients.add(websocket)
    print(f"[WS] Client connected ({len(connected_clients)} active)")
    try:
        await websocket.wait_closed()
    finally:
        connected_clients.discard(websocket)
        print(f"[WS] Client disconnected ({len(connected_clients)} active)")


async def broadcast_frames() -> None:
    last_sent: dict[str, int] = {}
    while True:
        if not connected_clients:
            await asyncio.sleep(0.15)
            continue

        outbound_messages: list[str] = []
        with sessions_lock:
            for ident, session in sessions.items():
                if session.latest_frame is None:
                    continue
                if last_sent.get(ident) == session.frame_index:
                    continue

                ok, jpeg = cv2.imencode(".jpg", session.latest_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if not ok:
                    continue

                payload = {
                    "type": "frame",
                    "birdId": ident,
                    "status": "TRACKING",
                    "jpegBase64": base64.b64encode(jpeg.tobytes()).decode("ascii"),
                }
                outbound_messages.append(json.dumps(payload))
                last_sent[ident] = session.frame_index

        if outbound_messages:
            dead_clients = set()
            for client in list(connected_clients):
                try:
                    for message in outbound_messages:
                        await client.send(message)
                except Exception:
                    dead_clients.add(client)
            for client in dead_clients:
                connected_clients.discard(client)

        await asyncio.sleep(0.033)   # ~30 fps cap — prevents receiver lagging behind 20 fps sender


async def websocket_main() -> None:
    async with websockets.serve(websocket_handler, WS_HOST, WS_PORT, max_size=2_000_000):
        print(f"[WS] Live feed websocket ready at ws://{WS_HOST}:{WS_PORT}{WS_PATH}")
        await broadcast_frames()


net_thread = threading.Thread(target=network_loop, daemon=True)
net_thread.start()

print("[Base Station] Receiver started with local dashboard websocket bridge.")
try:
    asyncio.run(websocket_main())
except KeyboardInterrupt:
    print("\n[Base Station] Receiver stopped.")
    time.sleep(0.1)