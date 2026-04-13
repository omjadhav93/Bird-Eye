# ─────────────────────────────────────────────────────────────
# mesh_main.py
#
# Entry point for a BIRD process.
# Starts the mesh node, joins the swarm, and (if elected leader)
# runs the formation commander when the base sends an area spec.
#
# Run on each bird:
#   python mesh_main.py --id 1
#   python mesh_main.py --id 2
#   ...
#
# Run on base station (separate terminal):
#   python base_mesh.py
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


# ── Zone callback ───────────────────────────────────────────────

def on_zone_received(zone: dict) -> None:
    """
    Called (on any bird) when a ZONE_ASSIGN message is processed.
    In production: forward to the flight controller to programme waypoints.
    """
    print(f"\n[BIRD] ✈ Zone assigned → {json.dumps(zone, indent=2)}\n")
    # TODO: convert zone waypoints → MAVLink SET_POSITION_TARGET_GLOBAL_INT
    #       and push to flight controller via pymavlink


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

    node = MeshNode(
        bird_id        = args.id,
        get_location   = get_location,
        on_zone_assign = on_zone_received,
    )
    node.start()

    time.sleep(2)  # let discovery settle

    if args.leader:
        node.trigger_election()
        time.sleep(1)

    commander = FormationCommander(node)

    print(f"\n[Bird-{args.id}] Mesh node running. Waiting for formation orders …")
    print( "  (In production, base station sends area spec via ZONE_ASSIGN message.)")
    print( "  Press Ctrl+C to quit.\n")

    # ── Demo: if forced leader, deploy a test formation after 5 s ──
    if args.leader:
        time.sleep(5)
        alive = node.get_peers()
        print(f"[Bird-{args.id}] Alive peers: {[p.bird_id for p in alive]}")

        # Example circular area spec (adjust to real AO)
        area_spec = {
            "shape"     : "circle",
            "center_lat": args.lat,
            "center_lon": args.lon,
            "radius_m"  : 1000.0,
            "offset_deg": 0.0,
        }
        commander.plan_and_deploy(area_spec)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[Bird] Shutting down …")
        node.stop()


if __name__ == '__main__':
    main()
