# Builds the table describing our data centers.
#   python src/build_regions.py          -> data/regions.csv      (5 regions, main results)
#   python src/build_regions.py --all    -> data/regions_11.csv   (all 11 US regions, robustness check)
# REAL: carbon (Google 2024) and electricity price (EIA, industrial rate by state).
# ASSUMED: GPU capacity, GPU rental price, cooling overhead (PUE).
import os
import sys
import pandas as pd
from download_carbon import OUR_REGIONS   # the 5 main regions

HERE = os.path.dirname(__file__)
CARBON = os.path.join(HERE, "..", "data", "raw", "gcp_region_carbon_2024.csv")
EIA = os.path.join(HERE, "..", "data", "eia_industrial_electricity.csv")

# ASSUMED: approximate location and GPU rental price ($ per GPU-hour) of each region
SITE = {
    "us-east4":    dict(lat=39.0, lon=-77.5,  price_per_gpu_hr=2.10),
    "us-east5":    dict(lat=40.0, lon=-83.0,  price_per_gpu_hr=2.10),
    "us-east1":    dict(lat=33.2, lon=-80.0,  price_per_gpu_hr=1.95),
    "us-east2":    dict(lat=33.7, lon=-84.4,  price_per_gpu_hr=2.00),
    "us-central1": dict(lat=41.3, lon=-95.9,  price_per_gpu_hr=2.00),
    "us-central2": dict(lat=36.3, lon=-95.3,  price_per_gpu_hr=1.90),
    "us-south1":   dict(lat=32.8, lon=-96.8,  price_per_gpu_hr=1.85),
    "us-west1":    dict(lat=45.6, lon=-121.2, price_per_gpu_hr=2.25),
    "us-west2":    dict(lat=34.1, lon=-118.2, price_per_gpu_hr=2.40),
    "us-west3":    dict(lat=40.8, lon=-111.9, price_per_gpu_hr=2.15),
    "us-west4":    dict(lat=36.2, lon=-115.1, price_per_gpu_hr=2.20),
}

# ASSUMED: GPUs available per region. Both setups have 60 GPUs in total, so the
# 11-region run has the same overall scarcity, just spread over more places.
CAPACITY_5 = {"us-east4": 16, "us-west1": 12, "us-central1": 12, "us-south1": 10, "us-east1": 10}
CAPACITY_11 = {"us-east4": 8, "us-east5": 4, "us-east1": 5, "us-east2": 5, "us-central1": 6,
               "us-central2": 5, "us-south1": 5, "us-west1": 6, "us-west2": 5, "us-west3": 5, "us-west4": 6}

PUE = 1.10  # extra electricity for cooling etc. (1.10 = 10% overhead). Assumption.

if __name__ == "__main__":
    use_all = "--all" in sys.argv
    capacity = CAPACITY_11 if use_all else CAPACITY_5
    regions = list(capacity) if use_all else OUR_REGIONS
    out_path = os.path.join(HERE, "..", "data", "regions_11.csv" if use_all else "regions.csv")

    carbon = pd.read_csv(CARBON).rename(columns={
        "Google Cloud Region": "region",
        "Location": "location",
        "Grid carbon intensity (gCO2eq / kWh)": "carbon_g_per_kwh",
    })[["region", "location", "carbon_g_per_kwh"]]

    eia = pd.read_csv(EIA)
    eia["elec_price_per_kwh"] = eia["industrial_cents_per_kwh"] / 100   # cents -> dollars

    rows = []
    for region in regions:
        row = carbon[carbon.region == region].iloc[0].to_dict()                  # real carbon
        row["elec_price_per_kwh"] = float(eia[eia.region == region]["elec_price_per_kwh"].iloc[0])  # real price
        row.update(SITE[region])                                                 # assumed location + GPU price
        row["gpu_capacity"] = capacity[region]                                   # assumed capacity
        row["pue"] = PUE
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False))
    print("\ntotal GPUs:", out.gpu_capacity.sum(), "| saved to", os.path.abspath(out_path))