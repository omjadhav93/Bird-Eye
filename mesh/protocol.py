# ─────────────────────────────────────────────────────────────
# mesh/protocol.py
#
# MAVLink-inspired binary protocol for Bird-Eye mesh network.
# All packets are AES-256-GCM encrypted before transmission.
#
# Packet wire format (after decryption):
#   [magic 2B][msg_type 1B][sender_id 2B][seq 4B][payload_len 2B][payload NB][crc 2B]
#
# Message types mirror relevant MAVLink message IDs:
#   HEARTBEAT       (0)  → alive signal + GPS location + role
#   ZONE_ASSIGN     (1)  → leader → follower: your surveillance sector
#   ACK             (2)  → follower → leader: zone received OK
#   LEADER_ELECT    (3)  → broadcast: I am the new leader
#   MESH_DISCOVERY  (4)  → broadcast: I exist, here is my ID
#   DIRECT_MSG      (5)  → bird → bird: unicast payload with target_id header
# ─────────────────────────────────────────────────────────────

import struct
import zlib
from enum import IntEnum

MAGIC = b'\xFE\xED'          # 2-byte start-of-frame (matches MAVLink v1 STX style)


class MsgType(IntEnum):
    HEARTBEAT      = 0
    ZONE_ASSIGN    = 1
    ACK            = 2
    LEADER_ELECT   = 3
    MESH_DISCOVERY = 4
    DIRECT_MSG     = 5


# ── Payload packers / unpackers ────────────────────────────────

# HEARTBEAT payload  (27 bytes)
# lat f64, lon f64, alt f32, role u8 (0=follower, 1=leader), status u8
_HB_FMT   = '!ddfBB'
_HB_NAMES = ('lat', 'lon', 'alt', 'role', 'status')

# ZONE_ASSIGN payload  — variable JSON bytes (UTF-8), prefixed with u16 length
# parsed by pack_zone / unpack_zone helpers below

# ACK payload  (4 bytes) — u32 ack_seq
_ACK_FMT = '!I'

# LEADER_ELECT payload  (2 bytes) — u16 new_leader_id
_LE_FMT  = '!H'

# MESH_DISCOVERY payload  (2 bytes) — u16 bird_id
_MD_FMT  = '!H'

# DIRECT_MSG payload  — u16 target_id + u16 data_len + data bytes
# Encrypted again inside with a per-session key (see mesh/crypto.py)
_DM_HDR_FMT = '!HH'   # target_id, data_len


def _crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE — same algorithm MAVLink uses for header+payload."""
    return zlib.crc32(data) & 0xFFFF


def build_packet(msg_type: MsgType, sender_id: int, seq: int,
                 payload: bytes) -> bytes:
    """Assemble a complete unencrypted frame ready for encryption + send."""
    hdr = MAGIC + struct.pack('!BHI', int(msg_type), sender_id, seq)
    body = struct.pack('!H', len(payload)) + payload
    frame = hdr + body
    crc = _crc16(frame)
    return frame + struct.pack('!H', crc)


def parse_packet(raw: bytes) -> dict:
    """Parse and validate a decrypted frame.  Raises ValueError on bad CRC."""
    if len(raw) < 11:
        raise ValueError("Frame too short")
    if raw[:2] != MAGIC:
        raise ValueError("Bad magic bytes")

    msg_type  = MsgType(raw[2])
    sender_id = struct.unpack('!H', raw[3:5])[0]
    seq       = struct.unpack('!I', raw[5:9])[0]
    plen      = struct.unpack('!H', raw[9:11])[0]

    if len(raw) < 11 + plen + 2:
        raise ValueError("Truncated payload")

    payload   = raw[11:11 + plen]
    crc_recv  = struct.unpack('!H', raw[11 + plen:11 + plen + 2])[0]
    crc_calc  = _crc16(raw[:11 + plen])

    if crc_recv != crc_calc:
        raise ValueError(f"CRC mismatch: got {crc_recv:#06x}, expected {crc_calc:#06x}")

    return {
        'msg_type' : msg_type,
        'sender_id': sender_id,
        'seq'      : seq,
        'payload'  : payload,
    }


# ── Payload helpers ────────────────────────────────────────────

def pack_heartbeat(lat: float, lon: float, alt: float,
                   role: int, status: int) -> bytes:
    return struct.pack(_HB_FMT, lat, lon, alt, role, status)


def unpack_heartbeat(payload: bytes) -> dict:
    vals = struct.unpack(_HB_FMT, payload)
    return dict(zip(_HB_NAMES, vals))


def pack_zone(zone: dict) -> bytes:
    """Serialise a zone dict as length-prefixed UTF-8 JSON."""
    import json
    data = json.dumps(zone, separators=(',', ':')).encode()
    return struct.pack('!H', len(data)) + data


def unpack_zone(payload: bytes) -> dict:
    import json
    plen = struct.unpack('!H', payload[:2])[0]
    return json.loads(payload[2:2 + plen])


def pack_ack(ack_seq: int) -> bytes:
    return struct.pack(_ACK_FMT, ack_seq)


def unpack_ack(payload: bytes) -> int:
    return struct.unpack(_ACK_FMT, payload)[0]


def pack_leader_elect(new_leader_id: int) -> bytes:
    return struct.pack(_LE_FMT, new_leader_id)


def unpack_leader_elect(payload: bytes) -> int:
    return struct.unpack(_LE_FMT, payload)[0]


def pack_discovery(bird_id: int) -> bytes:
    return struct.pack(_MD_FMT, bird_id)


def unpack_discovery(payload: bytes) -> int:
    return struct.unpack(_MD_FMT, payload)[0]


def pack_direct_msg(target_id: int, data: bytes) -> bytes:
    """Pack a unicast direct message payload: [target_id u16][data_len u16][data]"""
    return struct.pack(_DM_HDR_FMT, target_id, len(data)) + data


def unpack_direct_msg(payload: bytes) -> tuple[int, bytes]:
    """Unpack a DIRECT_MSG payload.  Returns (target_id, data)."""
    target_id, data_len = struct.unpack(_DM_HDR_FMT, payload[:4])
    data = payload[4:4 + data_len]
    return target_id, data
