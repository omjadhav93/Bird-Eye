# ─────────────────────────────────────────────────────────────
# streaming/encoder.py
# Handles AES-256 encryption and the FFmpeg encoding subprocess.
# ─────────────────────────────────────────────────────────────

import subprocess
import struct
import socket
import threading
import imageio_ffmpeg
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from Crypto.Util.Padding import pad

KEY = b'12345678901234567890123456789012'  # 32 bytes (AES-256)


def _encrypt_chunk(data: bytes) -> bytes:
    iv = get_random_bytes(16)
    cipher = AES.new(KEY, AES.MODE_CBC, iv)
    return iv + cipher.encrypt(pad(data, AES.block_size))


class RTPEncoder:
    """Wraps FFmpeg + AES-256 + UDP sender into one tidy object."""

    def __init__(self, host: str, port: int, width: int = 640, height: int = 480, fps: int = 20):
        self.host = host
        self.port = port
        self._seq = 0

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self._ffmpeg = subprocess.Popen([
            ffmpeg_exe,
            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            '-s', f'{width}x{height}',
            '-r', str(fps),
            '-i', '-',
            '-an',
            '-c:v', 'libx264',
            '-preset', 'ultrafast',
            '-tune', 'zerolatency',
            '-crf', '18',
            '-f', 'mpegts',
            'pipe:1'
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

        # Background thread: read encoded data and send over UDP
        self._sender = threading.Thread(target=self._send_loop, daemon=True)
        self._sender.start()

        print(f"[RTPEncoder] Streaming to {host}:{port}")

    def _send_loop(self) -> None:
        first_send = True
        while True:
            raw = self._ffmpeg.stdout.read(1024)
            if not raw:
                print("[DEBUG] FFmpeg produced NO data. Encoder send loop exiting!")
                break
            packet = struct.pack('!Q', self._seq) + _encrypt_chunk(raw)
            try:
                self._sock.sendto(packet, (self.host, self.port))
                if first_send:
                    print(f"[DEBUG] Successfully transmitted first UDP packet to {self.host}:{self.port}!")
                    first_send = False
            except Exception as e:
                print(f"[RTPEncoder] UDP send error: {e}")
            self._seq += 1

    def write_frame(self, frame_bytes: bytes) -> None:
        """Push a raw BGR frame into the FFmpeg encoder."""
        try:
            self._ffmpeg.stdin.write(frame_bytes)
        except Exception as e:
            print(f"[RTPEncoder] FFmpeg write error: {e}")
            raise
