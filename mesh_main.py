# ─────────────────────────────────────────────────────────────
# mesh_main.py
#
# Entry point for a BIRD process.
# Starts the mesh node, joins the swarm, participates in leader election,
# and waits idle until the BASE station sends an area spec to the leader.
#
# Flow
# ────
#   1. All birds start and broadcast heartbeats.
#   2. Leader election runs automatically (or forced with --leader).
#   3. Birds hover / hold position.
#   4. Base station sends ZONE_ASSIGN(is_area_spec=True) to the leader.
#   5. Leader's on_zone_received fires → calls commander.plan_and_deploy().
#   6. Leader unicasts individual zones to each follower.
#   7. Followers' on_zone_received fires → fly to assigned zone.
#
# Run on each bird:
#   python -m mesh_main --id 1
#   python -m mesh_main --id 2
#   ...
#
# Run on base station (separate terminal):
#   python -m base_station.base_mesh
# ─────────────────────────────────────────────────────────────

import argparse
import logging
import time
import json
import threading

from mesh.node import MeshNode
from formation.commander import FormationCommander

logging.basicConfig(
    level  = logging.INFO,
    format = '%(asctime)s  %(name)-12s %(levelname)-8s %(message)s',
    datefmt= '%H:%M:%S',
)

# ── Simulated GPS — replace with real GPS driver in production ──
# In production, read from flight controller via MAVLink:
#   master = mavutil.mavlink_connection('/dev/ttyUSB0', baud=57600)
#   msg = master.recv_match(type='GLOBAL_POSITION_INT', blocking=True)
#   lat = msg.lat / 1e7;  lon = msg.lon / 1e7;  alt = msg.alt / 1000

_gps_lock = threading.Lock()
_gps = {'lat': 0.0, 'lon': 0.0, 'alt': 50.0}   # default (overwritten by GPS)


def get_location() -> tuple[float, float, float]:
    with _gps_lock:
        return _gps['lat'], _gps['lon'], _gps['alt']


def set_location(lat: float, lon: float, alt: float) -> None:
    with _gps_lock:
        _gps['lat'] = lat
        _gps['lon'] = lon
        _gps['alt'] = alt


# ── Main ────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description='Bird-Eye mesh node')
    parser.add_argument('--id',  type=int, required=True, help='Unique bird ID (1–65535)')
    parser.add_argument('--lat', type=float, default=28.6139, help='Initial latitude')
    parser.add_argument('--lon', type=float, default=77.2090, help='Initial longitude')
    parser.add_argument('--alt', type=float, default=50.0,   help='Altitude metres AGL')
    parser.add_argument('--leader', action='store_true',    help='Force leader role (testing)')
    args = parser.parse_args()

    set_location(args.lat, args.lon, args.alt)

    # ── Callbacks (closures so they capture node + commander) ───

    def on_zone_received(zone: dict) -> None:
        """
        Called when a ZONE_ASSIGN arrives addressed to this bird.

        Two cases:
          • is_area_spec=True  → the base sent the overall area to the leader.
                                 Leader splits it among all birds.
          • normal zone        → follower received its individual flight zone.
                                 Forward to flight controller.
        """
        if zone.get('is_area_spec') and node.is_leader:
            print(f"\n[Bird-{args.id}] 📡 Area spec received from base. Planning formation …")
            commander.plan_and_deploy(zone)
        else:
            print(f"\n[Bird-{args.id}] ✈ Zone assigned → {json.dumps(zone, indent=2)}\n")
            # TODO: convert zone waypoints → MAVLink SET_POSITION_TARGET_GLOBAL_INT
            #       and push to flight controller via pymavlink

    def on_direct_received(sender_id: int, data: bytes) -> None:
        """
        Called when another bird sends a unicast DIRECT_MSG to this bird.
        """
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError:
            text = data.hex()
        print(f"\n[Bird-{args.id}] 📨 Direct msg from Bird-{sender_id}: {text}\n")

    # ── Node setup ──────────────────────────────────────────────

    node = MeshNode(
        bird_id        = args.id,
        get_location   = get_location,
        on_zone_assign = on_zone_received,
        on_direct_msg  = on_direct_received,
    )
    node.start()

    time.sleep(2)  # let discovery settle

    if args.leader:
        node.trigger_election()
        time.sleep(1)

    commander = FormationCommander(node)

    print(f"\n[Bird-{args.id}] Mesh node up. Holding position — waiting for base area spec …")
    print( "  Press Ctrl+C to quit.\n")

    # ── Idle loop — all formation action is event-driven ────────
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[Bird] Shutting down …")
        node.stop()


if __name__ == '__main__':
    main()
