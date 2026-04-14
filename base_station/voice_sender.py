import socket
import json
import os
import time

import whisper
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

EDGE_IP = "127.0.0.1"
PORT = 6001  # COMMAND PORT

KEY = b'12345678901234567890123456789012'


# ==============================
# STT
# ==============================
class STT:
    def __init__(self):
        self.model = whisper.load_model("small")

    def transcribe(self, file):
        result = self.model.transcribe(file)
        return result["text"], result.get("confidence", 1.0)


# ==============================
# PARSER
# ==============================
class Parser:
    MAP = {
        "take off": "TAKEOFF",
        "land": "LAND",
        "track target": "TRACK_TARGET",
        "stop tracking": "STOP_TRACKING",
        "return home": "RETURN_HOME",
        "start scan": "START_SCAN",
        "hold position": "HOLD",
        "emergency": "EMERGENCY"
    }

    def parse(self, text):
        text = text.lower().strip()

        # STRICT MATCH ONLY
        for phrase in self.MAP:
            if phrase == text:
                return self.MAP[phrase]

        return None

# ==============================
# SECURE CHANNEL
# ==============================
class SecureChannel:
    def __init__(self, key):
        self.aes = AESGCM(key)

    def encrypt(self, data):
        nonce = os.urandom(12)
        payload = json.dumps(data).encode()
        return nonce + self.aes.encrypt(nonce, payload, None)


# ==============================
# MAIN
# ==============================
def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    stt = STT()
    parser = Parser()
    secure = SecureChannel(KEY)

    while True:
        print("\n🎤 Processing command.wav...")

        text, conf = stt.transcribe("command.wav")

        print("[RAW TEXT]:", text)

        cmd = parser.parse(text)

        print("[PARSED CMD]:", cmd)

        if cmd:
            payload = secure.encrypt({"command": cmd})
            sock.sendto(payload, (EDGE_IP, 6001))
            print("[SENT COMMAND]:", cmd)
        else:
            print("❌ No valid command detected")

        input("\n👉 Update command.wav and press Enter...")

if __name__ == "__main__":
    main()