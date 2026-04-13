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

from base_station.mesh.node import BaseStationNode

logging.basicConfig(
    level  = logging.INFO,
    format = '%(asctime)s  %(name)-12s %(levelname)-8s %(message)s',
    datefmt= '%H:%M:%S',
)

BASE_ID   = 0          # base station is always ID 0
MESH_PORT = 6001


def send_area_spec_to_leader(node: BaseStationNode, area_spec: dict) -> bool:
    """
    Try to send the surveillance area spec to the current leader.
    Returns True if sent, False if no leader is known yet.

    The area spec is wrapped in a ZONE_ASSIGN with target_id = leader_id
    and a special 'is_area_spec': True flag so the leader knows to run
    plan_and_deploy() rather than treating it as its own flight zone.
    """
    leader_id = node.leader_id
    if leader_id is None:
        print("[BASE] No leader elected yet. Will retry …")
        return False

    payload = {'target_id': leader_id, 'is_area_spec': True, **area_spec}
    node.send_zone(leader_id, payload)
    print(f"[BASE] Area spec sent to leader Bird-{leader_id}")
    return True


def _deploy_when_ready(node: BaseStationNode, area_spec: dict,
                       initial_delay: float = 20.0, retry_interval: float = 5.0) -> None:
    """
    Background thread: wait initial_delay seconds, then retry every
    retry_interval seconds until the area spec is successfully delivered.
    """
    time.sleep(initial_delay)
    while True:
        if send_area_spec_to_leader(node, area_spec):
            break
        time.sleep(retry_interval)


def main() -> None:
    node = BaseStationNode()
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

    # Deploy area spec: wait 20s for the swarm to settle, then retry every 5s
    # until a leader is known and the spec is accepted.
    threading.Thread(
        target=_deploy_when_ready,
        args=[node, area_spec],
        kwargs={'initial_delay': 20.0, 'retry_interval': 5.0},
        daemon=True,
        name='base-deploy',
    ).start()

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
