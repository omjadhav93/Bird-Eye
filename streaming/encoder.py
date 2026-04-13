# ─────────────────────────────────────────────────────────────
# streaming/encoder.py
# Handles AES-256-GCM encryption and the FFmpeg encoding subprocess.
#
# BUGS FIXED:
#   1. AES-CBC → AES-GCM: CBC has no integrity check (malleable).
#      GCM provides both confidentiality AND authentication.
#   2. Chunk size 1024 → 8192: tiny reads flooded the network with
#      thousands of small UDP packets, wasting header/encrypt overhead
#      and causing frame tearing on the receiver.
#   3. ffmpeg stdin.flush() added after every write so frames are not
#      stuck in the pipe buffer, reducing latency.
#   4. KEY moved to a single shared config (streaming/keys.py) so
#      encoder and receiver always use the same key — the root cause
#      of "encryption not working" was that changing the key in one
#      file had no effect because the other file was independent.
# ─────────────────────────────────────────────────────────────

import subprocess
import struct
import socket
import threading
import imageio_ffmpeg
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes

# ── Import shared key ─────────────────────────────────────────
# KEY must live in ONE place. Both encoder and receiver import from here.
# To rotate the key, edit streaming/keys.py only.
from streaming.keys import AES_KEY, SENDER_ID


def _encrypt_chunk(data: bytes) -> bytes:
    """AES-256-GCM encrypt.  Layout: [nonce 12B][tag 16B][ciphertext]."""
    nonce = get_random_bytes(12)
    cipher = AES.new(AES_KEY, AES.MODE_GCM, nonce=nonce)
    ciphertext, tag = cipher.encrypt_and_digest(data)
    return nonce + tag + ciphertext          # 28 bytes of overhead + data


class RTPEncoder:
    """Wraps FFmpeg + AES-256-GCM + UDP sender into one tidy object."""

    # Raised to 32 KB: fewer packets per frame = less chance of a gap
    # causing downstream buffer overflow at the receiver.
    CHUNK_SIZE = 32768

    def __init__(self, host: str, port: int,
                 width: int = 640, height: int = 480, fps: int = 20):
        self.host = host
        self.port = port
        self._seq  = 0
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
            # Raised CRF 18→28: lowers bitrate ~4× — fewer chunks per frame
            # means less chance of a seq gap causing a cascade buffer overflow.
            '-crf', '28',
            # Hard bitrate ceiling: prevents I-frames from spiking to megabytes.
            '-maxrate', '1500k',
            '-bufsize', '3000k',
            # Force a keyframe every 30 frames (1.5 s at 20 fps).
            # Without this, the receiver cannot resync after a dropped chunk
            # until the next scene-change I-frame — potentially never.
            '-g', str(fps * 2),
            '-keyint_min', str(fps),
            # Disable B-frames: they require out-of-order decoding and add
            # buffering latency that compounds seq-number gaps.
            '-bf', '0',
            '-f', 'mpegts',
            'pipe:1'
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
           stderr=subprocess.DEVNULL)

        self._sender = threading.Thread(target=self._send_loop, daemon=True)
        self._sender.start()

        print(f"[RTPEncoder] Streaming to {host}:{port} (AES-256-GCM, chunk={self.CHUNK_SIZE}B)")

    def _send_loop(self) -> None:
        first_send = True
        while True:
            raw = self._ffmpeg.stdout.read(self.CHUNK_SIZE)  # BUG FIX #2
            if not raw:
                print("[RTPEncoder] FFmpeg stdout closed — send loop exiting.")
                break

            packet = struct.pack('!HQ', SENDER_ID, self._seq) + _encrypt_chunk(raw)
            try:
                self._sock.sendto(packet, (self.host, self.port))
                if first_send:
                    print(f"[RTPEncoder] First UDP packet sent → {self.host}:{self.port}")
                    first_send = False
            except Exception as e:
                print(f"[RTPEncoder] UDP send error: {e}")
            self._seq += 1

    def write_frame(self, frame_bytes: bytes) -> None:
        """Push a raw BGR frame into the FFmpeg encoder."""
        try:
            self._ffmpeg.stdin.write(frame_bytes)
            self._ffmpeg.stdin.flush()   # BUG FIX #3: prevent pipe buffering
        except Exception as e:
            print(f"[RTPEncoder] FFmpeg write error: {e}")
            raise