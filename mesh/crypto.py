# ─────────────────────────────────────────────────────────────
# mesh/crypto.py
#
# AES-256-GCM encryption layer for mesh network packets.
# Identical scheme to the existing video encoder (streaming/encoder.py)
# so the project uses ONE encryption standard throughout.
#
# Wire layout (encrypted packet):
#   [nonce 12B][tag 16B][ciphertext]
#
# Key lives in streaming/keys.py (single source of truth).
# ─────────────────────────────────────────────────────────────

from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes

# Re-use the project-wide AES key.
# Rotate the key in streaming/keys.py only.
from streaming.keys import AES_KEY

NONCE_LEN = 12
TAG_LEN   = 16
OVERHEAD  = NONCE_LEN + TAG_LEN   # 28 bytes added per packet


def encrypt(plaintext: bytes) -> bytes:
    """AES-256-GCM encrypt.  Returns [nonce 12B][tag 16B][ciphertext]."""
    nonce = get_random_bytes(NONCE_LEN)
    cipher = AES.new(AES_KEY, AES.MODE_GCM, nonce=nonce)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext)
    return nonce + tag + ciphertext


def decrypt(data: bytes) -> bytes:
    """AES-256-GCM decrypt.  Raises ValueError on authentication failure."""
    if len(data) < OVERHEAD:
        raise ValueError(f"Encrypted packet too short ({len(data)}B < {OVERHEAD}B)")
    nonce      = data[:NONCE_LEN]
    tag        = data[NONCE_LEN:OVERHEAD]
    ciphertext = data[OVERHEAD:]
    cipher = AES.new(AES_KEY, AES.MODE_GCM, nonce=nonce)
    try:
        return cipher.decrypt_and_verify(ciphertext, tag)
    except Exception:
        raise ValueError("GCM authentication tag mismatch — packet tampered or wrong key")
