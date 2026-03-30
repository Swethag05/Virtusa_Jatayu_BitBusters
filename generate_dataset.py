"""
FTTP Network Build Cost Dataset Generator
Generates synthetic but realistic telecom deployment cost data
"""

import numpy as np
import pandas as pd
import random
import os

np.random.seed(42)
random.seed(42)

REGIONS = ["North", "South", "East", "West", "Central", "Urban-Core", "Suburban", "Rural"]
ROAD_TYPES = ["Motorway", "A-Road", "B-Road", "Residential", "Rural-Track", "Urban-Street"]
TRENCHING_TYPES = ["Open-Cut", "Micro-Trenching", "Directional-Drilling", "Ploughing", "Existing-Duct"]
TERRAIN_TYPES = ["Flat", "Hilly", "Rock", "Urban", "Suburban"]

# Cost multipliers based on attributes
ROAD_TYPE_MULTIPLIERS = {
    "Motorway": 2.8, "A-Road": 2.0, "B-Road": 1.5,
    "Residential": 1.2, "Rural-Track": 0.9, "Urban-Street": 1.6
}
TRENCHING_MULTIPLIERS = {
    "Open-Cut": 1.0, "Micro-Trenching": 0.7, "Directional-Drilling": 2.5,
    "Ploughing": 0.6, "Existing-Duct": 0.3
}


def generate_site(site_num: int) -> dict:
    region = random.choice(REGIONS)
    road_type = random.choice(ROAD_TYPES)
    trenching_type = random.choice(TRENCHING_TYPES)
    duct_available = random.choice([True, False])

    premises_count = int(np.random.lognormal(mean=4.5, sigma=0.8))
    premises_count = max(10, min(2000, premises_count))

    fibre_length_km = round(np.random.gamma(shape=2.0, scale=0.8) + 0.1, 3)
    fibre_length_km = min(fibre_length_km, 15.0)

    road_mult = ROAD_TYPE_MULTIPLIERS[road_type]
    trench_mult = TRENCHING_MULTIPLIERS[trenching_type]
    duct_discount = 0.5 if duct_available else 1.0

    base_civil_per_km = 45000
    civil_work_cost = round(
        fibre_length_km * base_civil_per_km * road_mult * trench_mult * duct_discount
        + np.random.normal(0, 3000), 2
    )
    civil_work_cost = max(5000, civil_work_cost)

    material_cost = round(
        (fibre_length_km * 8000 + premises_count * 150)
        * (1 + np.random.normal(0, 0.1)), 2
    )
    material_cost = max(2000, material_cost)

    labour_cost = round(
        (fibre_length_km * 12000 + premises_count * 80)
        * (1 + np.random.normal(0, 0.08)), 2
    )
    labour_cost = max(2000, labour_cost)

    equipment_cost = round(
        (premises_count * 120 + fibre_length_km * 3000)
        * (1 + np.random.normal(0, 0.12)), 2
    )
    equipment_cost = max(1500, equipment_cost)

    subtotal = civil_work_cost + material_cost + labour_cost + equipment_cost
    overhead_cost = round(subtotal * np.random.uniform(0.08, 0.15), 2)

    total_cost = round(subtotal + overhead_cost, 2)

    return {
        "site_id": f"S{1000 + site_num:04d}",
        "region": region,
        "premises_count": premises_count,
        "fibre_length_km": fibre_length_km,
        "road_type": road_type,
        "trenching_type": trenching_type,
        "duct_available": duct_available,
        "material_cost": material_cost,
        "civil_work_cost": civil_work_cost,
        "labour_cost": labour_cost,
        "equipment_cost": equipment_cost,
        "overhead_cost": overhead_cost,
        "total_cost": total_cost,
    }


def generate_dataset(n_samples: int = 2000) -> pd.DataFrame:
    records = [generate_site(i) for i in range(n_samples)]
    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    df = generate_dataset(2000)
    os.makedirs(".", exist_ok=True)
    df.to_csv("fttp_cost_dataset.csv", index=False)
    print(f"Dataset generated: {len(df)} records")
    print(df.describe())
    print("\nSample record:")
    print(df.head(3).to_string())