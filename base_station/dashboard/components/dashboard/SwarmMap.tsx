"use client";

import { useEffect } from "react";
import { MapContainer, TileLayer, CircleMarker, Tooltip, useMap } from "react-leaflet";
import "leaflet/dist/leaflet.css";

// ---- Types ----------------------------------------------------------------

export interface SwarmNode {
  id: string;
  lat: number;
  lng: number;
  /** "online" | "warning" | "offline" | "base" */
  status: "online" | "warning" | "offline" | "base";
  label?: string;
}

interface SwarmMapProps {
  nodes?: SwarmNode[];
  center?: [number, number];
  zoom?: number;
}

// ---- Status → colour mapping ----------------------------------------------

const STATUS_COLORS: Record<SwarmNode["status"], string> = {
  online:  "var(--success, #22c55e)",
  warning: "var(--warning, #eab308)",
  offline: "var(--destructive, #dc2626)",
  base:    "var(--primary, #6366f1)",
};

// ---- Default demo nodes (same positions as the old hardcoded dots) --------

const DEFAULT_NODES: SwarmNode[] = [
  { id: "B1", lat: 34.056, lng: -118.239, status: "online",  label: "BIRD-01" },
  { id: "B2", lat: 34.048, lng: -118.251, status: "warning", label: "BIRD-02" },
  { id: "B3", lat: 34.061, lng: -118.232, status: "online",  label: "BIRD-03" },
  { id: "B4", lat: 34.044, lng: -118.244, status: "base",    label: "BASE"    },
  { id: "B5", lat: 34.059, lng: -118.258, status: "offline", label: "BIRD-04" },
];

// ---- Small sub-component to invalidate map size after mount ---------------
function MapResizer() {
  const map = useMap();
  useEffect(() => {
    const t = setTimeout(() => map.invalidateSize(), 100);
    return () => clearTimeout(t);
  }, [map]);
  return null;
}

// ---- Main component -------------------------------------------------------

export function SwarmMap({
  nodes  = DEFAULT_NODES,
  center = [34.0522, -118.2437],
  zoom   = 13,
}: SwarmMapProps) {
  return (
    <MapContainer
      center={center}
      zoom={zoom}
      scrollWheelZoom
      style={{ width: "100%", height: "100%", background: "#0d1117" }}
      zoomControl={false}
    >
      <MapResizer />

      {/* Esri World Imagery (satellite) */}
      <TileLayer
        url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        attribution='Tiles &copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, Aerogrid, IGN, IGP, UPR-EGP, and the GIS User Community'
        maxZoom={19}
      />

      {/* Dark overlay to match dashboard palette */}
      <TileLayer
        url="https://{s}.basemaps.cartocdn.com/dark_only_labels/{z}/{x}/{y}{r}.png"
        attribution='&copy; <a href="https://carto.com/">CARTO</a>'
        opacity={0.6}
      />

      {nodes.map((node) => (
        <CircleMarker
          key={node.id}
          center={[node.lat, node.lng]}
          radius={node.status === "base" ? 10 : 7}
          pathOptions={{
            color:       STATUS_COLORS[node.status],
            fillColor:   STATUS_COLORS[node.status],
            fillOpacity: 0.9,
            weight:      node.status === "base" ? 3 : 2,
            dashArray:   node.status === "offline" ? "4 3" : undefined,
          }}
        >
          <Tooltip
            permanent={node.status === "base"}
            direction="top"
            offset={[0, -10]}
            className="swarm-tooltip"
          >
            <span style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.06em" }}>
              {node.label ?? node.id}
            </span>
          </Tooltip>
        </CircleMarker>
      ))}
    </MapContainer>
  );
}
