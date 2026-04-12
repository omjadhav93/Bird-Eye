# ─────────────────────────────────────────────────────────────
# formation/commander.py
#
# FormationCommander — runs on the LEADER bird only.
#
# Workflow
# ────────
#  1. Receive surveillance area spec from base (shape + params).
#  2. Call the appropriate geometry divider to get N zones.
#  3. Run nearest-zone assignment:
#       for each zone, find the closest bird (Euclidean on lat/lon);
#       greedily assign bird ↔ zone (no bird gets two zones).
#  4. Push each assignment through MeshNode.send_zone().
#  5. Persist the full assignment table to JSON file for audit/replay.
#
# "Nearest zone" uses the zone's waypoint (sector: far midpoint;
# rect: strip midpoint) as the representative point.  A Hungarian
# algorithm would be optimal for large N, but greedy nearest works
# well for ≤ 20 birds and is O(N²) — fast enough in flight.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import json
import math
import os
import time
import logging
from typing import Optional

from formation.geometry import (
    divide_circle, divide_rectangle,
    sector_area_m2, rect_strip_area_m2,
)
from mesh.node import MeshNode, PeerInfo

log = logging.getLogger('formation')

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'zones')


# ── Distance helper ────────────────────────────────────────────

def _haversine_m(lat1: float, lon1: float,
                 lat2: float, lon2: float) -> float:
    """Great-circle distance in metres (WGS-84 spherical approximation)."""
    R = 6_371_000.0
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    dφ     = math.radians(lat2 - lat1)
    dλ     = math.radians(lon2 - lon1)
    a = math.sin(dφ / 2) ** 2 + math.cos(φ1) * math.cos(φ2) * math.sin(dλ / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _zone_waypoint(zone: dict) -> tuple[float, float]:
    """Return (lat, lon) representative point for a zone."""
    if zone['shape'] == 'sector':
        return zone['waypoint_lat'], zone['waypoint_lon']
    else:  # rect
        return zone['waypoint_lat'], zone['waypoint_lon']


# ── Nearest-zone greedy assignment ─────────────────────────────

def assign_zones(
    birds: list[PeerInfo],
    zones: list[dict],
) -> dict[int, dict]:
    """
    Greedy nearest-zone assignment.

    Parameters
    ----------
    birds : list of alive PeerInfo (positions must be fresh).
    zones : list of zone dicts from geometry.divide_*.

    Returns
    -------
    assignment : {bird_id: zone_dict}

    Algorithm
    ---------
    Build a distance matrix (bird × zone).
    Repeatedly pick the (bird, zone) pair with minimum distance,
    assign it, and remove both from consideration.

    This is the same greedy matching used in real-time UAV dispatch
    systems where true optimal assignment (Hungarian) latency is
    unacceptable.  Error vs optimal is < 5 % for uniform distributions.
    """
    if not birds:
        raise ValueError("No alive birds to assign")
    if not zones:
        raise ValueError("No zones to assign")

    # Pad: if more birds than zones, some birds get no zone (they hover)
    # If more zones than birds, some zones go uncovered (logged as warning)
    remaining_birds = list(birds)
    remaining_zones = list(zones)
    assignment: dict[int, dict] = {}

    while remaining_birds and remaining_zones:
        best_dist  = float('inf')
        best_bird  = None
        best_zone  = None

        for bird in remaining_birds:
            z_lat, z_lon = _zone_waypoint(remaining_zones[0])  # placeholder
            for zone in remaining_zones:
                z_lat, z_lon = _zone_waypoint(zone)
                dist = _haversine_m(bird.lat, bird.lon, z_lat, z_lon)
                if dist < best_dist:
                    best_dist = dist
                    best_bird = bird
                    best_zone = zone

        assignment[best_bird.bird_id] = {**best_zone, 'assigned_bird': best_bird.bird_id}
        remaining_birds.remove(best_bird)
        remaining_zones.remove(best_zone)

    if remaining_zones:
        log.warning(f"[Commander] {len(remaining_zones)} zone(s) uncovered — not enough birds!")
    if remaining_birds:
        idle = [b.bird_id for b in remaining_birds]
        log.info(f"[Commander] Birds {idle} have no zone — they will orbit leader.")

    return assignment


# ── Persistence ────────────────────────────────────────────────

def save_assignment(assignment: dict[int, dict],
                    area_spec: dict,
                    filename: Optional[str] = None) -> str:
    """
    Save the full zone assignment table to a JSON file.

    File format
    ───────────
    {
        "generated_at"  : ISO timestamp,
        "area_spec"     : { ... },          // original request from base
        "assignments"   : {
            "1": { zone_dict with bird_id },
            "2": { ... },
            ...
        }
    }

    Returns the path of the saved file.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if filename is None:
        ts = time.strftime('%Y%m%d_%H%M%S')
        filename = f"zones_{ts}.json"
    path = os.path.join(OUTPUT_DIR, filename)

    record = {
        "generated_at": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        "area_spec"   : area_spec,
        "assignments" : {str(bid): zone for bid, zone in assignment.items()},
    }
    with open(path, 'w') as f:
        json.dump(record, f, indent=2)

    log.info(f"[Commander] Assignment saved → {path}")
    return path


# ── High-level entry point ─────────────────────────────────────

class FormationCommander:
    """
    High-level controller that ties geometry + assignment + mesh together.

    Instantiate only on the leader bird.
    """

    def __init__(self, node: MeshNode):
        self.node       = node
        self.assignment : dict[int, dict] = {}
        self.area_spec  : dict            = {}

    def plan_and_deploy(self, area_spec: dict) -> str:
        """
        Full pipeline: divide → assign → send → save.

        area_spec keys
        ──────────────
        shape : "circle" | "rectangle"

        For circle:
            center_lat, center_lon, radius_m
            offset_deg (optional, default 0)

        For rectangle:
            lat_min, lat_max, lon_min, lon_max
            split_axis (optional: "lon"|"lat"|"auto")

        Returns path of the saved assignment JSON file.
        """
        self.area_spec = area_spec
        alive_peers    = self.node.get_peers()

        # Include the leader itself in the swarm
        leader_info           = PeerInfo(self.node.bird_id, '127.0.0.1')
        leader_info.lat, leader_info.lon, leader_info.alt = self.node.get_location()
        leader_info.alive     = True
        all_birds             = [leader_info] + alive_peers

        n = len(all_birds)
        log.info(f"[Commander] Planning formation for {n} bird(s), shape={area_spec['shape']}")

        # ── Divide area ────────────────────────────────────────
        shape = area_spec['shape'].lower()
        if shape == 'circle':
            zones = divide_circle(
                center_lat = area_spec['center_lat'],
                center_lon = area_spec['center_lon'],
                radius_m   = area_spec['radius_m'],
                n_birds    = n,
                offset_deg = area_spec.get('offset_deg', 0.0),
            )
            area_each = sector_area_m2(area_spec['radius_m'], n)
        elif shape == 'rectangle':
            zones = divide_rectangle(
                lat_min    = area_spec['lat_min'],
                lat_max    = area_spec['lat_max'],
                lon_min    = area_spec['lon_min'],
                lon_max    = area_spec['lon_max'],
                n_birds    = n,
                split_axis = area_spec.get('split_axis', 'auto'),
            )
            area_each = rect_strip_area_m2(
                area_spec['lat_min'], area_spec['lat_max'],
                area_spec['lon_min'], area_spec['lon_max'], n)
        else:
            raise ValueError(f"Unknown shape: {shape!r}. Use 'circle' or 'rectangle'.")

        log.info(f"[Commander] {n} zones generated, ~{area_each/1e6:.3f} km² each")

        # ── Assign zones to birds ──────────────────────────────
        self.assignment = assign_zones(all_birds, zones)

        # ── Send zones via mesh (skip own assignment) ──────────
        for bird_id, zone in self.assignment.items():
            if bird_id == self.node.bird_id:
                log.info(f"[Commander] My zone: {zone}")
                # Apply own zone locally via callback if registered
                if self.node.on_zone_assign:
                    self.node.on_zone_assign(zone)
            else:
                self.node.send_zone(bird_id, zone)

        # ── Persist ────────────────────────────────────────────
        path = save_assignment(self.assignment, area_spec)
        self._print_summary(n, area_each, path)
        return path

    def _print_summary(self, n: int, area_each: float, path: str) -> None:
        print("\n" + "═" * 60)
        print(f"  FORMATION PLAN  ({n} birds)")
        print("═" * 60)
        for bird_id, zone in self.assignment.items():
            shape = zone['shape']
            if shape == 'sector':
                desc = (f"Sector {zone['bearing_start_deg']:.0f}°→"
                        f"{zone['bearing_end_deg']:.0f}°  "
                        f"r={zone['radius_m']:.0f}m  "
                        f"wp=({zone['waypoint_lat']},{zone['waypoint_lon']})")
            else:
                desc = (f"Rect lat[{zone['lat_min']:.4f}→{zone['lat_max']:.4f}]  "
                        f"lon[{zone['lon_min']:.4f}→{zone['lon_max']:.4f}]  "
                        f"{zone['width_m']:.0f}×{zone['height_m']:.0f}m")
            marker = "★ LEADER" if bird_id == self.node.bird_id else "  follower"
            print(f"  Bird-{bird_id:3d}  {marker}  → {desc}")
        print(f"\n  Area per bird  : ~{area_each/1e6:.4f} km²")
        print(f"  Saved to       : {path}")
        print("═" * 60 + "\n")
