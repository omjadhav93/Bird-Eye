import socket
import json
import os
import time
import threading

import whisper
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# ==============================
# IMPORT EXISTING SYSTEM
# ==============================
from control.brain import Brain   # YOUR EXISTING FILE


# ==============================
# CONFIG
# ==============================
EDGE_IP = "127.0.0.1"
PORT = 6000
CONTROL_FREQ = 200
CONF_THRESHOLD = 0.75

KEY = AESGCM.generate_key(bit_length=256)


# ==============================
# SPEECH TO TEXT
# ==============================
class STT:
    def __init__(self):
        self.model = whisper.load_model("small")

    def transcribe(self, file):
        result = self.model.transcribe(file)
        return result["text"], result.get("confidence", 1.0)


# ==============================
# COMMAND PARSER (STRICT)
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
        for phrase, cmd in self.MAP.items():
            if phrase in text:
                return cmd
        return None


# ==============================
# VALIDATOR
# ==============================
class Validator:
    def validate(self, cmd, confidence):
        if cmd is None:
            return False
        return confidence >= CONF_THRESHOLD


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

    def update(self, command):
        if command == "TAKEOFF":
            self.state = "FLIGHT"
            self.brain.set_mode("burst")

        elif command == "LAND":
            self.state = "LANDING"
            self.brain.set_mode("landing")

        elif command == "TRACK_TARGET":
            self.state = "TRACK"
            self.brain.set_mode("burst")

        elif command == "STOP_TRACKING":
            self.state = "SCAN"
            self.brain.set_mode("cruise")

        elif command == "RETURN_HOME":
            self.state = "RETURN"
            self.brain.set_mode("cruise")

        elif command == "START_SCAN":
            self.state = "SCAN"
            self.brain.set_mode("cruise")

        elif command == "HOLD":
            self.state = "HOLD"
            self.brain.set_mode("soar")

        elif command == "EMERGENCY":
            self.state = "FAILSAFE"

    def override(self, detections):
        if self.state == "HOLD":
            return []
        return detections


# ==============================
# COMMAND SERVER (EDGE SIDE)
# ==============================
class CommandReceiver(threading.Thread):
    def __init__(self, secure, shared_state):
        super().__init__(daemon=True)
        self.secure = secure
        self.shared_state = shared_state

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", PORT))

    def run(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
                payload = self.secure.decrypt(data)
                cmd = payload["command"]

                self.shared_state["command"] = cmd
                print("[RECEIVED CMD]", cmd)

            except Exception as e:
                pass


# ==============================
# VOICE SENDER (BASE SIDE)
# ==============================
class VoiceSender(threading.Thread):
    def __init__(self, secure):
        super().__init__(daemon=True)

        self.secure = secure
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.stt = STT()
        self.parser = CommandParser()
        self.validator = Validator()

    def run(self):
        while True:
            try:
                text, conf = self.stt.transcribe("command.wav")

                cmd = self.parser.parse(text)

                if self.validator.validate(cmd, conf):
                    payload = self.secure.encrypt({"command": cmd})
                    self.sock.sendto(payload, (EDGE_IP, PORT))

                    print("[SENT CMD]", cmd)

                time.sleep(2)

            except:
                pass


# ==============================
# REAL-TIME CONTROL LOOP
# ==============================
class ControlLoop(threading.Thread):
    def __init__(self, brain, behavior, shared_state):
        super().__init__(daemon=True)

        self.brain = brain
        self.behavior = behavior
        self.shared_state = shared_state

    def run(self):
        dt = 1.0 / CONTROL_FREQ

        while True:
            start = time.time()

            # 1. Handle command
            cmd = self.shared_state.get("command", None)
            if cmd:
                self.behavior.update(cmd)
                self.shared_state["command"] = None

            # 2. Sensor Inputs (replace later)
            frame = None
            detections = []
            imu = 0.0

            # 3. Behavior override
            detections = self.behavior.override(detections)

            # 4. CORE BRAIN LOOP (UNCHANGED)
            pwm = self.brain.tick(frame, detections, imu, dt)

            # 5. Output (replace with MAVLink later)
            print("[PWM]", pwm)

            # 6. Maintain 200Hz
            elapsed = time.time() - start
            time.sleep(max(0, dt - elapsed))


# ==============================
# MAIN SYSTEM
# ==============================
def main():

    # Shared memory (simple, fast)
    shared_state = {"command": None}

    # Core components
    brain = Brain()
    behavior = BehaviorEngine(brain)
    secure = SecureChannel(KEY)

    # Threads
    receiver = CommandReceiver(secure, shared_state)
    control = ControlLoop(brain, behavior, shared_state)
    voice = VoiceSender(secure)

    # Start system
    receiver.start()
    control.start()
    voice.start()

    receiver.join()
    control.join()
    voice.join()


if __name__ == "__main__":
    main()