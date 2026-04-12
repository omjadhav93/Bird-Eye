# ─────────────────────────────────────────────────────────────
# formation/geometry.py
#
# Surveillance area division algorithms.
#
# Two shapes are supported — both are standard in military UAV
# area-coverage doctrine:
#
#   SECTOR  (circle divided into equal pie-slice sectors)
#   ────────────────────────────────────────────────────
#   Used when the surveillance origin is known and the threat /
#   target can appear in any direction (border patrol, point
#   defence, perimeter watch).  Each bird owns one angular wedge
#   from the centre outward.  Sectors have minimal overlap and
#   provide 360° coverage — the same geometry used in real military
#   "wagon wheel" UAV formations (e.g. US Army FM 3-04.155).
#
#   GRID  (rectangle divided into equal strips or cells)
#   ──────────────────────────────────────────────────
#   Used for systematic area search / ISR (Intelligence,
#   Surveillance, Reconnaissance) when the AO (Area of Operations)
#   is a bounding box.  Each bird gets a column-strip so it can
#   run a lawnmower pattern independently.  Matches NATO STANAG 7023
#   area-search procedures.
#
# Output
# ──────
# Both functions return a list of zone dicts in the same schema:
#
#   {
#       "zone_id"   : int,       # 0-based index
#       "shape"     : "sector"|"rect",
#       # --- sector fields ---
#       "center_lat": float,
#       "center_lon": float,
#       "radius_m"  : float,
#       "bearing_start_deg": float,   # clockwise from North
#       "bearing_end_deg"  : float,
#       # --- rect fields ---
#       "lat_min"   : float,
#       "lat_max"   : float,
#       "lon_min"   : float,
#       "lon_max"   : float,
#   }
#
# GPS arithmetic uses the WGS-84 approximation (good to ~0.3% at
# the latitudes typical for military ops).
# ─────────────────────────────────────────────────────────────

from __future__ import annotations
import math

# Earth radius for WGS-84 mean spherical approximation
_R_EARTH_M = 6_371_000.0


# ── Coordinate helpers ─────────────────────────────────────────

def _offset_point(lat: float, lon: float,
                  bearing_deg: float, distance_m: float) -> tuple[float, float]:
    """
    Return (lat2, lon2) reached by travelling `distance_m` metres
    from (lat, lon) at `bearing_deg` degrees clockwise from North.
    Uses the spherical-earth direct formula (Vincenty simplified).
    """
    lat_r  = math.radians(lat)
    lon_r  = math.radians(lon)
    brng_r = math.radians(bearing_deg)
    d_r    = distance_m / _R_EARTH_M

    lat2 = math.asin(
        math.sin(lat_r) * math.cos(d_r) +
        math.cos(lat_r) * math.sin(d_r) * math.cos(brng_r)
    )
    lon2 = lon_r + math.atan2(
        math.sin(brng_r) * math.sin(d_r) * math.cos(lat_r),
        math.cos(d_r) - math.sin(lat_r) * math.sin(lat2)
    )
    return math.degrees(lat2), math.degrees(lon2)


def _lat_m_per_deg() -> float:
    """Metres per degree of latitude (constant on spherical earth)."""
    return math.pi * _R_EARTH_M / 180.0


def _lon_m_per_deg(lat: float) -> float:
    """Metres per degree of longitude at a given latitude."""
    return _lat_m_per_deg() * math.cos(math.radians(lat))


# ── Shape generators ───────────────────────────────────────────

def divide_circle(
    center_lat: float,
    center_lon: float,
    radius_m: float,
    n_birds: int,
    offset_deg: float = 0.0,
) -> list[dict]:
    """
    Divide a circular area into `n_birds` equal angular sectors.

    Parameters
    ----------
    center_lat, center_lon : WGS-84 centre of the circle.
    radius_m               : Radius of the circle in metres.
    n_birds                : Number of sectors (= number of birds).
    offset_deg             : Rotate all sectors by this many degrees
                             clockwise from North (useful to align a
                             sector boundary with terrain features).

    Returns
    -------
    List of zone dicts (one per bird), schema described in module docstring.
    """
    if n_birds < 1:
        raise ValueError("n_birds must be ≥ 1")

    sector_deg = 360.0 / n_birds
    zones = []
    for i in range(n_birds):
        start = (offset_deg + i * sector_deg) % 360.0
        raw_end = start + sector_deg
        end = raw_end if raw_end == 360.0 else raw_end % 360.0
        zones.append({
            "zone_id"           : i,
            "shape"             : "sector",
            "center_lat"        : center_lat,
            "center_lon"        : center_lon,
            "radius_m"          : radius_m,
            "bearing_start_deg" : round(start, 4),
            "bearing_end_deg"   : round(end,   4),
            # Convenience: midpoint bearing (best heading for the bird)
            "bearing_mid_deg"   : round((start + sector_deg / 2) % 360.0, 4),
            # Convenience: GPS of the sector's far midpoint
            "waypoint_lat"      : None,   # filled below
            "waypoint_lon"      : None,
        })
        wp_lat, wp_lon = _offset_point(
            center_lat, center_lon,
            zones[-1]["bearing_mid_deg"],
            radius_m * 0.75   # fly to 75 % of radius to keep view of full sector
        )
        zones[-1]["waypoint_lat"] = round(wp_lat, 7)
        zones[-1]["waypoint_lon"] = round(wp_lon, 7)

    return zones


def divide_rectangle(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    n_birds: int,
    split_axis: str = 'auto',
) -> list[dict]:
    """
    Divide a rectangular AO into `n_birds` equal strips.

    Parameters
    ----------
    lat_min / lat_max / lon_min / lon_max : Bounding box in WGS-84.
    n_birds      : Number of strips.
    split_axis   : 'lon'  → vertical strips (each bird sweeps N–S)
                   'lat'  → horizontal strips (each bird sweeps E–W)
                   'auto' → split along the longer axis in metres.

    Returns
    -------
    List of zone dicts, schema as above.
    """
    if n_birds < 1:
        raise ValueError("n_birds must be ≥ 1")

    mid_lat = (lat_min + lat_max) / 2
    width_m  = abs(lon_max - lon_min) * _lon_m_per_deg(mid_lat)
    height_m = abs(lat_max - lat_min) * _lat_m_per_deg()

    if split_axis == 'auto':
        split_axis = 'lon' if width_m >= height_m else 'lat'

    zones = []

    if split_axis == 'lon':
        # Vertical strips — divide longitude range
        lon_step = (lon_max - lon_min) / n_birds
        for i in range(n_birds):
            z_lon_min = lon_min + i * lon_step
            z_lon_max = z_lon_min + lon_step
            mid_lon   = (z_lon_min + z_lon_max) / 2
            mid_lat_z = (lat_min + lat_max) / 2
            zones.append({
                "zone_id"   : i,
                "shape"     : "rect",
                "lat_min"   : round(lat_min,   7),
                "lat_max"   : round(lat_max,   7),
                "lon_min"   : round(z_lon_min, 7),
                "lon_max"   : round(z_lon_max, 7),
                # Recommended lawnmower start corner (SW)
                "waypoint_lat": round(lat_min,   7),
                "waypoint_lon": round(mid_lon,   7),
                "width_m"   : round(width_m / n_birds, 1),
                "height_m"  : round(height_m, 1),
            })
    else:
        # Horizontal strips — divide latitude range
        lat_step = (lat_max - lat_min) / n_birds
        for i in range(n_birds):
            z_lat_min = lat_min + i * lat_step
            z_lat_max = z_lat_min + lat_step
            mid_lat_z = (z_lat_min + z_lat_max) / 2
            mid_lon   = (lon_min + lon_max) / 2
            zones.append({
                "zone_id"   : i,
                "shape"     : "rect",
                "lat_min"   : round(z_lat_min, 7),
                "lat_max"   : round(z_lat_max, 7),
                "lon_min"   : round(lon_min,   7),
                "lon_max"   : round(lon_max,   7),
                "waypoint_lat": round(mid_lat_z, 7),
                "waypoint_lon": round(lon_min,   7),
                "width_m"   : round(width_m, 1),
                "height_m"  : round(height_m / n_birds, 1),
            })

    return zones


# ── Area / size helpers (for logging / UI) ─────────────────────

def sector_area_m2(radius_m: float, n_birds: int) -> float:
    """Area of one sector in square metres."""
    return math.pi * radius_m ** 2 / n_birds


def rect_strip_area_m2(lat_min: float, lat_max: float,
                       lon_min: float, lon_max: float,
                       n_birds: int) -> float:
    """Area of one rectangle strip in square metres."""
    mid_lat  = (lat_min + lat_max) / 2
    width_m  = abs(lon_max - lon_min) * _lon_m_per_deg(mid_lat)
    height_m = abs(lat_max - lat_min) * _lat_m_per_deg()
    return width_m * height_m / n_birds
