# ─────────────────────────────────────────────────────────────
# mesh/node.py
#
# MeshNode — runs on BIRDS only (NOT the base station).
# For the base station see base_station/mesh/node.py (BaseStationNode).
#
# Responsibilities
# ────────────────
# 1. DISCOVERY   Broadcast MESH_DISCOVERY on startup so every peer
#                learns who is alive (IP → bird_id mapping).
#
# 2. HEARTBEAT   Every HEARTBEAT_INTERVAL seconds send:
#                  lat, lon, alt, role, status
#                This doubles as the "alive" signal.  If a peer misses
#                DEAD_THRESHOLD consecutive heartbeats it is marked dead.
#
# 3. LEADER ELECTION (Bully algorithm, lightweight)
#                The bird with the numerically HIGHEST bird_id that is
#                alive becomes leader.  On startup, or when the current
#                leader goes silent, any bird can trigger an election by
#                broadcasting LEADER_ELECT with its own ID.  All peers
#                that have a higher ID re-broadcast with their ID; the
#                highest wins.
#
# 4. DIRECT_MSG  Any bird can send an encrypted unicast message to any
#                other bird (or the leader) via send_direct(target_id, data).
#                The payload is double-encrypted: outer swarm AES-GCM key
#                (present on all nodes) PLUS an inner per-pair derived key
#                so only the two endpoints can read the content.
#
# 5. RECEIVE LOOP  Background thread decrypts every inbound packet,
#                  dispatches to the right handler, and invokes registered
#                  callbacks so the rest of the application can react.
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

from mesh.protocol import (
    MsgType, build_packet, parse_packet,
    pack_heartbeat, unpack_heartbeat,
    pack_zone, unpack_zone,
    pack_ack, unpack_ack,
    pack_leader_elect, unpack_leader_elect,
    pack_discovery, unpack_discovery,
    pack_direct_msg, unpack_direct_msg,
)
from mesh.crypto import encrypt, decrypt, derive_pair_key, encrypt_with_key, decrypt_with_key

log = logging.getLogger('mesh')

# ── Timing constants ──────────────────────────────────────────
HEARTBEAT_INTERVAL = 1.0    # seconds between heartbeat broadcasts
DEAD_THRESHOLD     = 5      # missed heartbeats before peer marked dead
ELECTION_TIMEOUT   = 2.0    # wait this long for a higher-ID reply before claiming leader

MESH_PORT          = 6001   # separate from video stream port (6000)
BROADCAST_ADDR     = '255.255.255.255'
MAX_PACKET         = 65535


class PeerInfo:
    """Everything the node knows about one remote bird."""

    def __init__(self, bird_id: int, addr: str):
        self.bird_id   = bird_id
        self.addr      = addr          # IP string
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


class MeshNode:
    """
    One bird mesh node.  Instantiate once per bird process.

    Parameters
    ----------
    bird_id : int
        Unique 16-bit ID for this bird (1–65535).
    get_location : callable → (lat, lon, alt)
        Called every heartbeat cycle to get the current GPS position.
    on_zone_assign : callable(zone: dict) → None, optional
        Called when this bird receives a ZONE_ASSIGN message addressed to it.
    on_direct_msg : callable(sender_id: int, data: bytes) → None, optional
        Called when this bird receives a DIRECT_MSG addressed to it.
        ``data`` is the fully decrypted inner payload.
    """

    def __init__(
        self,
        bird_id: int,
        get_location: Callable[[], tuple[float, float, float]],
        on_zone_assign: Callable[[dict], None] | None = None,
        on_direct_msg: Callable[[int, bytes], None] | None = None,
    ):
        self.bird_id        = bird_id
        self.get_location   = get_location
        self.on_zone_assign = on_zone_assign
        self.on_direct_msg  = on_direct_msg
        self.is_base        = False   # birds are never base

        self.peers: dict[int, PeerInfo] = {}   # bird_id → PeerInfo
        self._peers_lock  = threading.Lock()

        self.leader_id: Optional[int] = None
        self._is_leader   = False
        self._seq         = 0
        self._seq_lock    = threading.Lock()

        self._running     = False
        self._sock        = self._make_socket()
        self._election_in_progress = False

        log.info(f"[MeshNode {self.bird_id}] Initialised (BIRD)")

    # ── Socket setup ───────────────────────────────────────────

    def _make_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind(('', MESH_PORT))
        sock.settimeout(0.5)
        return sock

    # ── Sequence counter ───────────────────────────────────────

    def _next_seq(self) -> int:
        with self._seq_lock:
            s = self._seq
            self._seq += 1
        return s

    # ── Low-level send ─────────────────────────────────────────

    def _send(self, msg_type: MsgType, payload: bytes,
              addr: str = BROADCAST_ADDR) -> None:
        frame     = build_packet(msg_type, self.bird_id, self._next_seq(), payload)
        encrypted = encrypt(frame)
        try:
            self._sock.sendto(encrypted, (addr, MESH_PORT))
        except OSError as e:
            log.warning(f"[MeshNode {self.bird_id}] Send error to {addr}: {e}")

    # ── Public API ─────────────────────────────────────────────

    def start(self) -> None:
        """Start background threads: receiver, heartbeat, peer watchdog."""
        self._running = True
        threading.Thread(target=self._recv_loop,      daemon=True, name='mesh-recv').start()
        threading.Thread(target=self._heartbeat_loop, daemon=True, name='mesh-hb').start()
        threading.Thread(target=self._watchdog_loop,  daemon=True, name='mesh-wd').start()
        # Announce presence immediately
        self._send(MsgType.MESH_DISCOVERY, pack_discovery(self.bird_id))
        log.info(f"[MeshNode {self.bird_id}] Started — broadcasting on :{MESH_PORT}")

    def stop(self) -> None:
        self._running = False
        self._sock.close()
        log.info(f"[MeshNode {self.bird_id}] Stopped.")

    @property
    def is_leader(self) -> bool:
        return self._is_leader

    def get_peers(self) -> list[PeerInfo]:
        """Return a snapshot of all currently alive peers."""
        with self._peers_lock:
            return [p for p in self.peers.values() if p.alive]

    def send_zone(self, target_id: int, zone: dict) -> None:
        """Leader → follower: assign a surveillance zone (broadcast with target_id routing)."""
        with self._peers_lock:
            peer = self.peers.get(target_id)
        if peer is None:
            log.warning(f"[MeshNode {self.bird_id}] send_zone: unknown peer {target_id}")
            return
        payload = pack_zone({'target_id': target_id, **zone})
        # Broadcast so same-machine testing works; target_id in payload does the routing.
        self._send(MsgType.ZONE_ASSIGN, payload)
        log.info(f"[MeshNode {self.bird_id}] → Bird-{target_id}: zone assigned")

    def send_direct(self, target_id: int, data: bytes) -> None:
        """
        Send an encrypted unicast message to another bird or the leader.

        Double-encryption strategy:
          - Outer layer: swarm AES-256-GCM key (all nodes can decrypt frame)
          - Inner layer: per-pair AES-256-GCM key derived from swarm key +
            min/max(sender_id, target_id) — only the two endpoints can read
            the actual payload bytes.

        Parameters
        ----------
        target_id : int
            bird_id of the recipient bird (or leader).
        data : bytes
            Raw payload to deliver.  Keep below ~60 KB (single UDP frame).
        """
        with self._peers_lock:
            peer = self.peers.get(target_id)
        if peer is None:
            log.warning(f"[MeshNode {self.bird_id}] send_direct: unknown peer {target_id}")
            return
        # Inner encryption with the pair-derived key
        pair_key     = derive_pair_key(self.bird_id, target_id)
        inner_cipher = encrypt_with_key(pair_key, data)
        payload      = pack_direct_msg(target_id, inner_cipher)
        # Broadcast so same-machine testing works; only the target can decrypt the inner layer.
        self._send(MsgType.DIRECT_MSG, payload)
        log.info(f"[MeshNode {self.bird_id}] → Bird-{target_id}: direct msg ({len(data)}B)")

    def trigger_election(self) -> None:
        """Broadcast my candidacy; wait to see if anyone outbids me."""
        if self.is_base:
            return
        if self._election_in_progress:
            return   # already running an election — don't stack
        self._election_in_progress = True
        try:
            log.info(f"[MeshNode {self.bird_id}] Starting leader election …")
            self._send(MsgType.LEADER_ELECT, pack_leader_elect(self.bird_id))
            # Give higher-ID peers time to respond
            time.sleep(ELECTION_TIMEOUT)
            # If no higher-ID bird responded, we win
            with self._peers_lock:
                higher = [p for p in self.peers.values()
                          if p.alive and p.bird_id > self.bird_id]
            if not higher:
                self._claim_leadership()
        finally:
            self._election_in_progress = False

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
                log.debug(f"[MeshNode {self.bird_id}] Decrypt/parse error from {src_ip}: {e}")
                continue

            sender_id = parsed['sender_id']
            if sender_id == self.bird_id:
                continue   # ignore own broadcast echo

            self._dispatch(parsed, src_ip)

    def _dispatch(self, parsed: dict, src_ip: str) -> None:
        mt        = parsed['msg_type']
        sender_id = parsed['sender_id']
        payload   = parsed['payload']

        if mt == MsgType.HEARTBEAT:
            self._handle_heartbeat(sender_id, src_ip, payload)

        elif mt == MsgType.MESH_DISCOVERY:
            self._handle_discovery(sender_id, src_ip)

        elif mt == MsgType.LEADER_ELECT:
            self._handle_leader_elect(sender_id, payload)

        elif mt == MsgType.ZONE_ASSIGN:
            self._handle_zone_assign(payload)

        elif mt == MsgType.DIRECT_MSG:
            self._handle_direct_msg(sender_id, payload)

        elif mt == MsgType.ACK:
            ack_seq = unpack_ack(payload)
            log.debug(f"[MeshNode {self.bird_id}] ACK seq={ack_seq} from Bird-{sender_id}")

    # ── Message handlers ───────────────────────────────────────

    def _handle_heartbeat(self, sender_id: int, src_ip: str, payload: bytes) -> None:
        hb = unpack_heartbeat(payload)
        with self._peers_lock:
            if sender_id not in self.peers:
                self.peers[sender_id] = PeerInfo(sender_id, src_ip)
                log.info(f"[MeshNode {self.bird_id}] New peer: Bird-{sender_id} @ {src_ip}")
            self.peers[sender_id].update(hb, src_ip)

        # Track who the network thinks is leader
        if hb['role'] == 1:
            self.leader_id = sender_id

    def _handle_discovery(self, sender_id: int, src_ip: str) -> None:
        with self._peers_lock:
            if sender_id not in self.peers:
                self.peers[sender_id] = PeerInfo(sender_id, src_ip)
                log.info(f"[MeshNode {self.bird_id}] Discovered Bird-{sender_id} @ {src_ip}")
        # Reply with our own discovery so they learn about us
        self._send(MsgType.MESH_DISCOVERY, pack_discovery(self.bird_id), addr=src_ip)

    def _handle_leader_elect(self, sender_id: int, payload: bytes) -> None:
        candidate_id = unpack_leader_elect(payload)
        log.info(f"[MeshNode {self.bird_id}] Election msg: candidate={candidate_id}")

        if self.bird_id > candidate_id:
            # I have a higher ID — enter my own election so I eventually claim leadership
            threading.Thread(target=self.trigger_election, daemon=True,
                             name=f'mesh-elect-{self.bird_id}').start()
        elif candidate_id > self.bird_id:
            # Someone with a higher ID is running — yield
            self.leader_id  = candidate_id
            self._is_leader = False

    def _handle_zone_assign(self, payload: bytes) -> None:
        zone = unpack_zone(payload)
        if zone.get('target_id') != self.bird_id:
            return   # not addressed to me
        log.info(f"[MeshNode {self.bird_id}] Zone received: {zone}")
        # ACK back via broadcast so same-machine testing works
        self._send(MsgType.ACK, pack_ack(self._seq))
        if self.on_zone_assign:
            self.on_zone_assign(zone)

    def _handle_direct_msg(self, sender_id: int, payload: bytes) -> None:
        """Receive a unicast direct message."""
        target_id, inner_cipher = unpack_direct_msg(payload)
        if target_id != self.bird_id:
            return   # not addressed to me (shouldn't happen on unicast, safety check)
        # Decrypt the inner layer using the pair-derived key
        pair_key = derive_pair_key(sender_id, self.bird_id)
        try:
            data = decrypt_with_key(pair_key, inner_cipher)
        except Exception as e:
            log.warning(f"[MeshNode {self.bird_id}] DIRECT_MSG inner-decrypt failed from Bird-{sender_id}: {e}")
            return
        log.info(f"[MeshNode {self.bird_id}] ← Bird-{sender_id}: direct msg ({len(data)}B)")
        if self.on_direct_msg:
            self.on_direct_msg(sender_id, data)

    def _claim_leadership(self) -> None:
        self._is_leader = True
        self.leader_id  = self.bird_id
        log.info(f"[MeshNode {self.bird_id}] ★ I AM NOW LEADER ★")
        # Announce victory
        self._send(MsgType.LEADER_ELECT, pack_leader_elect(self.bird_id))

    # ── Background loops ───────────────────────────────────────

    def _heartbeat_loop(self) -> None:
        while self._running:
            lat, lon, alt = self.get_location()
            role   = 1 if self._is_leader else 0
            status = 1   # 1 = operational
            payload = pack_heartbeat(lat, lon, alt, role, status)
            self._send(MsgType.HEARTBEAT, payload)
            time.sleep(HEARTBEAT_INTERVAL)

    def _watchdog_loop(self) -> None:
        """Mark peers dead if they stop sending heartbeats."""
        while self._running:
            time.sleep(HEARTBEAT_INTERVAL)
            with self._peers_lock:
                for peer in self.peers.values():
                    was_alive = peer.alive
                    peer.check_alive()
                    if was_alive and not peer.alive:
                        log.warning(f"[MeshNode {self.bird_id}] Bird-{peer.bird_id} DEAD (timeout)")
                        # If the dead bird was the leader, trigger election
                        if peer.bird_id == self.leader_id and not self.is_base:
                            threading.Thread(
                                target=self.trigger_election, daemon=True).start()
