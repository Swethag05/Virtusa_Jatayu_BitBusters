"""
Data Retrieval Agent
Validates and enriches planner inputs, calculates derived features
"""

import math
from typing import Any, Dict
from agents.base_agent import BaseAgent, AgentResult, AgentStatus

VALID_ROAD_TYPES = ["Motorway", "A-Road", "B-Road", "Residential", "Rural-Track", "Urban-Street"]
VALID_TRENCHING = ["Open-Cut", "Micro-Trenching", "Directional-Drilling", "Ploughing", "Existing-Duct"]
VALID_REGIONS = ["North", "South", "East", "West", "Central", "Urban-Core", "Suburban", "Rural"]

TERRAIN_FIBRE_MULTIPLIER = {
    "Flat": 1.0, "Suburban": 1.1, "Urban": 1.2, "Hilly": 1.35, "Rock": 1.6
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in km."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class DataRetrievalAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="DataRetrievalAgent",
            description="Validates planner inputs and computes derived GIS features"
        )

    def _execute(self, context: Dict[str, Any]) -> AgentResult:
        raw = context.get("planner_input", {})
        errors, warnings = [], []

        # --- Required field validation ---
        required = ["site_id", "premises_count", "road_type", "trenching_type"]
        for f in required:
            if f not in raw or raw[f] is None:
                errors.append(f"Missing required field: {f}")

        if errors:
            return AgentResult(agent_name=self.name, status=AgentStatus.FAILED, errors=errors)

        # --- Value range checks ---
        premises = int(raw.get("premises_count", 0))
        if not (1 <= premises <= 5000):
            errors.append(f"premises_count {premises} out of range [1, 5000]")

        road_type = raw.get("road_type", "")
        if road_type not in VALID_ROAD_TYPES:
            warnings.append(f"Unknown road_type '{road_type}'; defaulting to 'Residential'")
            road_type = "Residential"

        trenching = raw.get("trenching_type", "")
        if trenching not in VALID_TRENCHING:
            warnings.append(f"Unknown trenching_type '{trenching}'; defaulting to 'Open-Cut'")
            trenching = "Open-Cut"

        region = raw.get("region", "Urban-Core")
        if region not in VALID_REGIONS:
            warnings.append(f"Unknown region '{region}'; defaulting to 'Urban-Core'")
            region = "Urban-Core"

        if errors:
            return AgentResult(agent_name=self.name, status=AgentStatus.FAILED, errors=errors)

        # --- Fibre length calculation ---
        fibre_length_km = raw.get("fibre_length_km")
        distance_to_node_m = raw.get("distance_to_node_m", 0)
        lat = raw.get("latitude")
        lon = raw.get("longitude")
        node_lat = raw.get("node_latitude", 28.65)
        node_lon = raw.get("node_longitude", 77.05)

        if fibre_length_km:
            fibre_length_km = float(fibre_length_km)
            method = "provided"
        elif lat and lon:
            aerial = haversine_km(lat, lon, node_lat, node_lon)
            terrain = raw.get("terrain", "Flat")
            mult = TERRAIN_FIBRE_MULTIPLIER.get(terrain, 1.0)
            fibre_length_km = round(aerial * mult * 1.15, 3)  # 15% route overhead
            method = "gis_calculated"
        elif distance_to_node_m:
            fibre_length_km = round(float(distance_to_node_m) / 1000 * 1.1, 3)
            method = "distance_estimated"
        else:
            fibre_length_km = round(premises * 0.005 + 0.5, 3)
            warnings.append("fibre_length_km estimated from premises count")
            method = "fallback"

        terrain = raw.get("terrain", "Flat")
        duct_available = bool(raw.get("duct_available", False))

        processed = {
            "site_id": raw["site_id"],
            "region": region,
            "premises_count": premises,
            "fibre_length_km": fibre_length_km,
            "road_type": road_type,
            "trenching_type": trenching,
            "duct_available": duct_available,
            "terrain": terrain,
            "latitude": lat,
            "longitude": lon,
            "node_latitude": node_lat,
            "node_longitude": node_lon,
            "distance_to_node_m": distance_to_node_m,
            "fibre_length_method": method,
        }

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.SUCCESS,
            data={"processed_input": processed},
            warnings=warnings,
            metadata={"fibre_calc_method": method},
        )