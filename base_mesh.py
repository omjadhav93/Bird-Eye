# ─────────────────────────────────────────────────────────────
# base_mesh.py
#
# Base station mesh process.
# Monitors the swarm and sends surveillance area specs to the leader.
#
# Run: python base_mesh.py
# ─────────────────────────────────────────────────────────────

import logging
import time
import json
import threading

from mesh.node import MeshNode
from mesh.protocol import MsgType, build_packet, pack_zone
from mesh.crypto import encrypt
import socket

logging.basicConfig(
    level  = logging.INFO,
    format = '%(asctime)s  %(name)-12s %(levelname)-8s %(message)s',
    datefmt= '%H:%M:%S',
)

BASE_ID   = 0          # base station is always ID 0
MESH_PORT = 6001


def get_location() -> tuple[float, float, float]:
    # Base station is fixed on the ground
    return 28.6139, 77.2090, 0.0


def on_zone_received(zone: dict) -> None:
    # Base shouldn't receive zone assignments; log if it does
    print(f"[BASE] Unexpected zone received: {zone}")


def send_area_spec_to_leader(node: MeshNode, area_spec: dict) -> None:
    """
    Find the current leader and send it the surveillance area spec.
    The leader will then divide and distribute zones to all followers.

    The area spec is wrapped in a ZONE_ASSIGN with target_id = leader_id
    and a special 'is_area_spec': True flag so the leader knows to run
    plan_and_deploy() rather than treating it as its own flight zone.
    """
    leader_id = node.leader_id
    if leader_id is None:
        print("[BASE] No leader elected yet. Waiting …")
        return

    payload = {'target_id': leader_id, 'is_area_spec': True, **area_spec}
    node.send_zone(leader_id, payload)
    print(f"[BASE] Area spec sent to leader Bird-{leader_id}")


def main() -> None:
    node = MeshNode(
        bird_id        = BASE_ID,
        get_location   = get_location,
        on_zone_assign = on_zone_received,
        is_base        = True,
    )
    node.start()
    print("[BASE] Base station mesh node running.")
    print("[BASE] Monitoring swarm …\n")

    # ── Wait for swarm to form ─────────────────────────────────
    time.sleep(5)

    # ── Define surveillance area ───────────────────────────────
    # Edit this block to change the mission area.
    # Choice of shape:
    #   "circle"    → best for perimeter / point-defence coverage
    #   "rectangle" → best for systematic ISR sweep of an AO

    area_spec = {
        "shape"     : "circle",
        "center_lat": 28.6139,
        "center_lon": 77.2090,
        "radius_m"  : 2000.0,    # 2 km radius circle
        "offset_deg": 0.0,
    }

    # Uncomment for rectangular AO instead:
    # area_spec = {
    #     "shape"     : "rectangle",
    #     "lat_min"   : 28.600,
    #     "lat_max"   : 28.630,
    #     "lon_min"   : 77.190,
    #     "lon_max"   : 77.230,
    #     "split_axis": "auto",
    # }

    peers = node.get_peers()
    print(f"[BASE] Alive birds: {[p.bird_id for p in peers]}")
    print(f"[BASE] Leader: Bird-{node.leader_id}")
    print(f"[BASE] Deploying area spec: {json.dumps(area_spec, indent=2)}\n")

    # Send area spec after 20 seconds without blocking the swarm status loop below
    threading.Timer(20.0, send_area_spec_to_leader, args=[node, area_spec]).start()

    try:
        while True:
            time.sleep(5)
            peers = node.get_peers()
            alive_ids = [p.bird_id for p in peers]
            print(f"[BASE] Swarm status — alive: {alive_ids}  leader: Bird-{node.leader_id}")
    except KeyboardInterrupt:
        print("\n[BASE] Shutting down …")
        node.stop()


if __name__ == '__main__':
    main()
