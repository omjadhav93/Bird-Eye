# ─────────────────────────────────────────────────────────────
# streaming/keys.py  ← NEW FILE (add to streaming/ package)
#
# WHY THIS FILE EXISTS:
#   The original code hardcoded the AES key independently in
#   encoder.py AND receiver.py.  That means:
#     • Changing one doesn't change the other → decryption silently
#       fails and packets are dropped, making it look like encryption
#       "isn't working" (the receiver still showed video because the
#       session object persisted from before the key change).
#     • Two copies = guaranteed drift over time.
#
# This single file is the ONLY place to edit the key.
# Both encoder.py and receiver.py import AES_KEY from here.
#
# SECURITY NOTE (for production / actual deployment):
#   - Do NOT commit this file to git. Add streaming/keys.py to .gitignore
#   - Load the key from an environment variable or a hardware secure element:
#       import os, binascii
#       AES_KEY = binascii.unhexlify(os.environ["BIRD_AES_KEY"])
#   - Rotate the key regularly and use a key-exchange protocol (e.g. ECDH)
#     instead of a static pre-shared key.
# ─────────────────────────────────────────────────────────────

AES_KEY: bytes = b'12345678901234567890123456789012'   # 32 bytes → AES-256

# Quick sanity check on import
assert len(AES_KEY) == 32, f"AES_KEY must be exactly 32 bytes, got {len(AES_KEY)}"

# Set this uniquely on each bird's device before deployment
SENDER_ID: int = 1   # Bird 1 → 2 → 3 etc.