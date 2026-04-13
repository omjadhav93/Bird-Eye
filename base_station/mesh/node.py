# ─────────────────────────────────────────────────────────────
# base_station/mesh/node.py
#
# BaseStationNode — runs ONLY on the base station.
#
# The base station is a PASSIVE observer.  It NEVER:
#   • sends heartbeats  (so the leader never counts it as a bird)
#   • participates in leader election
#   • receives or handles ZONE_ASSIGN / DIRECT_MSG
#
# It DOES:
#   • listen for HEARTBEAT packets so it can track swarm health
#   • reply to MESH_DISCOVERY probes (so birds can learn its IP
#     for future unicast messages, e.g. status reports)
#   • maintain a per-peer alive-table so base_mesh.py can query
#     which birds are up and who the current leader is
#   • expose send_zone() so base_mesh.py can push area specs to
#     the leader (this is a targeted unicast, not a broadcast)
#
# Protocol: MAVLink-inspired binary frames (see mesh/protocol.py)
# Encryption: AES-256-GCM  (see mesh/crypto.py)
# Transport: UDP broadcast on MESH_PORT
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import socket
import threading
import time
import logging
from typing import Callable, Optional

from .protocol import (
    MsgType, build_packet, parse_packet,
    pack_heartbeat, unpack_heartbeat,
    pack_zone,
    pack_ack, unpack_ack,
    pack_discovery, unpack_discovery,
)
from .crypto import encrypt, decrypt

log = logging.getLogger('base.mesh')

# ── Timing constants ──────────────────────────────────────────
HEARTBEAT_INTERVAL = 1.0    # expected interval between bird heartbeats
DEAD_THRESHOLD     = 5      # missed heartbeats before a bird is marked dead

MESH_PORT          = 6001
BROADCAST_ADDR     = '255.255.255.255'
MAX_PACKET         = 65535

BASE_ID            = 0      # base station always uses ID 0


class PeerInfo:
    """Track the last-known state of one remote bird."""

    def __init__(self, bird_id: int, addr: str):
        self.bird_id   = bird_id
        self.addr      = addr
        self.lat       = 0.0
        self.lon       = 0.0
        self.alt       = 0.0
        self.role      = 0             # 0=follower, 1=leader
        self.status    = 0
        self.last_seen = time.monotonic()
        self.alive     = True

    def update(self, hb: dict, addr: str) -> None:
        self.addr      = addr
        self.lat       = hb['lat']
        self.lon       = hb['lon']
        self.alt       = hb['alt']
        self.role      = hb['role']
        self.status    = hb['status']
        self.last_seen = time.monotonic()
        self.alive     = True

    def check_alive(self) -> bool:
        elapsed = time.monotonic() - self.last_seen
        self.alive = elapsed < HEARTBEAT_INTERVAL * DEAD_THRESHOLD
        return self.alive

    def __repr__(self) -> str:
        return (f"PeerInfo(id={self.bird_id}, addr={self.addr}, "
                f"alive={self.alive}, role={'LEADER' if self.role else 'FOLLOWER'}, "
                f"pos=({self.lat:.5f},{self.lon:.5f},{self.alt:.1f}m))")


class BaseStationNode:
    """
    Mesh node for the base station.

    Unlike MeshNode (birds), this node is a PASSIVE LISTENER:
      - No heartbeat sender thread
      - No leader election participation
      - No DIRECT_MSG / ZONE_ASSIGN reception

    The leader_id property reflects the leader as reported in
    heartbeat messages.  Use send_zone() to push an area spec.

    Parameters
    ----------
    on_bird_update : callable(peer: PeerInfo) → None, optional
        Invoked every time a bird heartbeat updates a peer record.
    """

    def __init__(
        self,
        on_bird_update: Callable[[PeerInfo], None] | None = None,
    ):
        self.bird_id        = BASE_ID          # fixed; never changes
        self.is_base        = True
        self.on_bird_update = on_bird_update

        self.peers: dict[int, PeerInfo] = {}   # bird_id → PeerInfo
        self._peers_lock  = threading.Lock()

        self.leader_id: Optional[int] = None

        self._seq      = 0
        self._seq_lock = threading.Lock()

        self._running  = False
        self._sock     = self._make_socket()

        log.info("[BaseStationNode] Initialised (BASE — receive-only)")

    # ── Socket setup ───────────────────────────────────────────

    def _make_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind(('', MESH_PORT))
        sock.settimeout(0.5)
        return sock

    # ── Sequence counter (only used for send_zone unicast) ─────

    def _next_seq(self) -> int:
        with self._seq_lock:
            s = self._seq
            self._seq += 1
        return s

    # ── Low-level send (unicast only — never broadcast) ────────

    def _send(self, msg_type: MsgType, payload: bytes, addr: str) -> None:
        """Send a unicast packet to a specific IP address."""
        frame     = build_packet(msg_type, self.bird_id, self._next_seq(), payload)
        encrypted = encrypt(frame)
        try:
            self._sock.sendto(encrypted, (addr, MESH_PORT))
        except OSError as e:
            log.warning(f"[BaseStationNode] Send error to {addr}: {e}")

    # ── Public API ─────────────────────────────────────────────

    def start(self) -> None:
        """Start receive thread and watchdog.  Does NOT start a heartbeat sender."""
        self._running = True
        threading.Thread(target=self._recv_loop,     daemon=True, name='base-recv').start()
        threading.Thread(target=self._watchdog_loop, daemon=True, name='base-wd').start()
        log.info(f"[BaseStationNode] Listening on :{MESH_PORT} (no heartbeat sent)")

    def stop(self) -> None:
        self._running = False
        self._sock.close()
        log.info("[BaseStationNode] Stopped.")

    def get_peers(self) -> list[PeerInfo]:
        """Return a snapshot of all currently alive birds."""
        with self._peers_lock:
            return [p for p in self.peers.values() if p.alive]

    def send_zone(self, target_id: int, zone: dict) -> None:
        """
        Send a ZONE_ASSIGN message to a specific bird (usually the leader).
        The target must be in the known peer list.
        """
        with self._peers_lock:
            peer = self.peers.get(target_id)
        if peer is None:
            log.warning(f"[BaseStationNode] send_zone: unknown peer {target_id}")
            return
        payload = pack_zone({'target_id': target_id, **zone})
        self._send(MsgType.ZONE_ASSIGN, payload, addr=peer.addr)
        log.info(f"[BaseStationNode] → Bird-{target_id}: area spec sent")

    # ── Receive loop ───────────────────────────────────────────

    def _recv_loop(self) -> None:
        while self._running:
            try:
                raw, (src_ip, _) = self._sock.recvfrom(MAX_PACKET)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                plain  = decrypt(raw)
                parsed = parse_packet(plain)
            except Exception as e:
                log.debug(f"[BaseStationNode] Decrypt/parse error from {src_ip}: {e}")
                continue

            sender_id = parsed['sender_id']
            if sender_id == BASE_ID:
                continue   # ignore own echoes (shouldn't happen since we don't broadcast)

            self._dispatch(parsed, src_ip)

    def _dispatch(self, parsed: dict, src_ip: str) -> None:
        mt        = parsed['msg_type']
        sender_id = parsed['sender_id']
        payload   = parsed['payload']

        if mt == MsgType.HEARTBEAT:
            self._handle_heartbeat(sender_id, src_ip, payload)

        elif mt == MsgType.MESH_DISCOVERY:
            self._handle_discovery(sender_id, src_ip)

        # All other msg types (LEADER_ELECT, ZONE_ASSIGN, DIRECT_MSG, ACK)
        # are irrelevant to the base station and intentionally ignored.

    # ── Message handlers ───────────────────────────────────────

    def _handle_heartbeat(self, sender_id: int, src_ip: str, payload: bytes) -> None:
        hb = unpack_heartbeat(payload)
        with self._peers_lock:
            if sender_id not in self.peers:
                self.peers[sender_id] = PeerInfo(sender_id, src_ip)
                log.info(f"[BaseStationNode] New bird: Bird-{sender_id} @ {src_ip}")
            self.peers[sender_id].update(hb, src_ip)
            peer = self.peers[sender_id]

        # Track the elected leader
        if hb['role'] == 1:
            if self.leader_id != sender_id:
                log.info(f"[BaseStationNode] Leader is now Bird-{sender_id}")
            self.leader_id = sender_id

        if self.on_bird_update:
            self.on_bird_update(peer)

    def _handle_discovery(self, sender_id: int, src_ip: str) -> None:
        """Register bird and reply with our own discovery so they know our IP."""
        with self._peers_lock:
            if sender_id not in self.peers:
                self.peers[sender_id] = PeerInfo(sender_id, src_ip)
                log.info(f"[BaseStationNode] Discovered Bird-{sender_id} @ {src_ip}")
        # Unicast discovery reply (not a heartbeat — just our ID)
        self._send(MsgType.MESH_DISCOVERY, pack_discovery(BASE_ID), addr=src_ip)

    # ── Watchdog ───────────────────────────────────────────────

    def _watchdog_loop(self) -> None:
        """Mark birds dead if their heartbeats stop arriving."""
        while self._running:
            time.sleep(HEARTBEAT_INTERVAL)
            with self._peers_lock:
                for peer in self.peers.values():
                    was_alive = peer.alive
                    peer.check_alive()
                    if was_alive and not peer.alive:
                        log.warning(f"[BaseStationNode] Bird-{peer.bird_id} DEAD (timeout)")
                        # If the dead bird was the known leader, clear leader_id
                        if peer.bird_id == self.leader_id:
                            log.warning("[BaseStationNode] Leader lost — waiting for new heartbeat")
                            self.leader_id = None
