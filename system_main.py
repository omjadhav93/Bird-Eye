import socket
import json
import os
import time
import threading

import whisper
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from control.brain import Brain


# ==============================
# CONFIG
# ==============================
EDGE_IP = "127.0.0.1"
PORT = 6001
TELEMETRY_PORT = 7001
CONTROL_FREQ = 200
CONF_THRESHOLD = 0.75

# ⚠️ MUST BE SAME ON BOTH SIDES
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
class CommandParser:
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
        text = text.lower()
        for k, v in self.MAP.items():
            if k in text:
                return v
        return None


# ==============================
# VALIDATOR
# ==============================
class Validator:
    def validate(self, cmd, conf):
        return cmd is not None and conf >= CONF_THRESHOLD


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

    def decrypt(self, data):
        nonce = data[:12]
        ciphertext = data[12:]
        return json.loads(self.aes.decrypt(nonce, ciphertext, None))


# ==============================
# BEHAVIOR ENGINE
# ==============================
class BehaviorEngine:
    def __init__(self, brain):
        self.brain = brain
        self.state = "IDLE"

    def update(self, cmd):
        self.state = cmd

        if cmd == "TAKEOFF":
            self.brain.set_mode("burst")

        elif cmd == "LAND":
            self.brain.set_mode("landing")

        elif cmd == "TRACK_TARGET":
            self.brain.set_mode("burst")

        elif cmd in ["STOP_TRACKING", "START_SCAN"]:
            self.brain.set_mode("cruise")

        elif cmd == "HOLD":
            self.brain.set_mode("soar")

        elif cmd == "RETURN_HOME":
            self.brain.set_mode("cruise")

        elif cmd == "EMERGENCY":
            print("[FAILSAFE TRIGGERED]")


# ==============================
# TELEMETRY (FIXED)
# ==============================
class TelemetrySender:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, state, pwm):
        data = {
            "state": state,
            "pwm": pwm,
            "timestamp": time.time()
        }
        self.sock.sendto(json.dumps(data).encode(), ("127.0.0.1", TELEMETRY_PORT))


# ==============================
# COMMAND RECEIVER
# ==============================
class CommandReceiver(threading.Thread):
    def __init__(self, secure, shared):
        super().__init__(daemon=True)
        self.secure = secure
        self.shared = shared

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", PORT))

    def run(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
                payload = self.secure.decrypt(data)

                self.shared["command"] = payload["command"]
                print("[CMD RECEIVED]", payload["command"])

            except Exception as e:
                print("[CMD ERROR]", e)


# ==============================
# CONTROL LOOP (REAL-TIME SAFE)
# ==============================
class ControlLoop(threading.Thread):
    def __init__(self, brain, behavior, shared):
        super().__init__(daemon=True)
        self.brain = brain
        self.behavior = behavior
        self.shared = shared
        self.telemetry = TelemetrySender()

    def run(self):
        dt = 1.0 / CONTROL_FREQ

        while True:
            start = time.time()

            # Handle command
            cmd = self.shared.get("command")
            if cmd:
                self.behavior.update(cmd)
                self.shared["command"] = None

            # Core brain
            pwm = self.brain.tick(None, [], 0.0, dt)

            # Send telemetry
            self.telemetry.send(self.behavior.state, pwm)

            print("[STATE]", self.behavior.state, "[PWM]", pwm)

            # Maintain real-time loop
            time.sleep(max(0, dt - (time.time() - start)))


# ==============================
# MAIN
# ==============================
def main():
    shared = {"command": None}

    brain = Brain()
    behavior = BehaviorEngine(brain)
    secure = SecureChannel(KEY)

    CommandReceiver(secure, shared).start()
    ControlLoop(brain, behavior, shared).start()

    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()