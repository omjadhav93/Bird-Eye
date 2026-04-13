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
#
# Per-pair keys for DIRECT_MSG:
#   derive_pair_key(a, b) → HKDF-SHA256(AES_KEY, info="pair:{min},{max}")
#   Symmetric — both endpoints derive the same key.
# ─────────────────────────────────────────────────────────────

import hashlib
import hmac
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


# ── Per-pair key derivation for DIRECT_MSG ─────────────────────────────

def _hkdf_expand(prk: bytes, info: bytes, length: int = 32) -> bytes:
    """
    Minimal HKDF-Expand (RFC 5869) using HMAC-SHA-256.
    No extract step needed here — AES_KEY is already high-entropy.
    """
    okm = b''
    t   = b''
    for i in range(1, -(-length // 32) + 1):   # ceil(length/32) blocks
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest()
        okm += t
    return okm[:length]


def derive_pair_key(bird_a: int, bird_b: int) -> bytes:
    """
    Derive a 32-byte AES key unique to the (bird_a, bird_b) pair.
    Symmetric: derive_pair_key(1, 2) == derive_pair_key(2, 1).
    """
    lo, hi = (bird_a, bird_b) if bird_a < bird_b else (bird_b, bird_a)
    info = f"bird-eye-pair:{lo}:{hi}".encode()
    return _hkdf_expand(AES_KEY, info)


def encrypt_with_key(key: bytes, plaintext: bytes) -> bytes:
    """AES-256-GCM encrypt with an explicit key (for per-pair inner layer)."""
    nonce = get_random_bytes(NONCE_LEN)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext)
    return nonce + tag + ciphertext


def decrypt_with_key(key: bytes, data: bytes) -> bytes:
    """AES-256-GCM decrypt with an explicit key.  Raises ValueError on failure."""
    if len(data) < OVERHEAD:
        raise ValueError(f"Inner ciphertext too short ({len(data)}B < {OVERHEAD}B)")
    nonce      = data[:NONCE_LEN]
    tag        = data[NONCE_LEN:OVERHEAD]
    ciphertext = data[OVERHEAD:]
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    try:
        return cipher.decrypt_and_verify(ciphertext, tag)
    except Exception:
        raise ValueError("Inner GCM tag mismatch — wrong pair key or tampered payload")
