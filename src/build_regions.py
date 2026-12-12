# build data/regions.csv, the table describing our 5 data centers.
import os
import pandas as pd
from download_carbon import OUR_REGIONS   # same list of 5 regions as Step 3

HERE = os.path.dirname(__file__)
CARBON = os.path.join(HERE, "..", "data", "raw", "gcp_region_carbon_2024.csv")
OUT = os.path.join(HERE, "..", "data", "regions.csv")

# Assumed numbers. Companies don't publish these, so we pick reasonable values.
# gpu_capacity = how many GPUs we pretend we can use in that region
# price = $ to rent one GPU for one hour
# elec_price = $ per kWh of electricity
ASSUMED = {
    "us-east4":    dict(lat=39.0, lon=-77.5,  gpu_capacity=16, price_per_gpu_hr=2.10, elec_price_per_kwh=0.085),
    "us-west1":    dict(lat=45.6, lon=-121.2, gpu_capacity=12, price_per_gpu_hr=2.25, elec_price_per_kwh=0.065),
    "us-central1": dict(lat=41.3, lon=-95.9,  gpu_capacity=12, price_per_gpu_hr=2.00, elec_price_per_kwh=0.060),
    "us-south1":   dict(lat=32.8, lon=-96.8,  gpu_capacity=10, price_per_gpu_hr=1.85, elec_price_per_kwh=0.070),
    "us-east1":    dict(lat=33.2, lon=-80.0,  gpu_capacity=10, price_per_gpu_hr=1.95, elec_price_per_kwh=0.075),
}
PUE = 1.10  # extra electricity for cooling etc. (1.10 = 10% overhead). Assumption.

if __name__ == "__main__":
    carbon = pd.read_csv(CARBON)
    carbon = carbon.rename(columns={
        "Google Cloud Region": "region",
        "Location": "location",
        "Grid carbon intensity (gCO2eq / kWh)": "carbon_g_per_kwh",
    })[["region", "location", "carbon_g_per_kwh"]]

    rows = []
    for region in OUR_REGIONS:
        row = carbon[carbon.region == region].iloc[0].to_dict()   # real carbon + name
        row.update(ASSUMED[region])                               # assumed columns
        row["pue"] = PUE
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print("\nsaved to", os.path.abspath(OUT))