#the shared "price list". For any job and any region, how much does it
# cost, how much carbon does it emit, and how much energy does it use?
import numpy as np
import pandas as pd
from jobs import HORIZON, REGIONS

# ASSUMPTIONS
KW_PER_GPU = 0.40            # electricity one GPU draws while working (kW)
TRANSFER_USD_PER_GB = 0.02   # cost to move a job's data to a region that isn't its home
CARBON_PRICE = 0.20          # $ per kg of CO2 (lets us add carbon and dollars together)
WAIT_PENALTY = 1.0           # $ cost for each hour a job waits to start
DROP_PENALTY = 500.0         # $ cost if a job never gets scheduled


def distance_matrix(regions):
    # straight-line km between every pair of regions (haversine formula)
    lat = np.radians(regions["lat"].values)
    lon = np.radians(regions["lon"].values)
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


class Problem:
    def __init__(self, jobs):
        self.jobs = jobs
        self.regions = pd.read_csv(REGIONS)
        self.R = len(self.regions)                                 # number of regions
        self.cap = self.regions["gpu_capacity"].values.astype(int)  # GPUs per region
        self.dist = distance_matrix(self.regions)

    def options(self, j):
        # every (region, start hour) job j could use, with what it would cost
        job = self.jobs.iloc[j]
        arrival, dur, slack = int(job["arrival"]), int(job["dur"]), int(job["slack"])
        last_start = min(arrival + slack, HORIZON - dur)           # latest start that still finishes in time
        opts = []
        for r in range(self.R):
            reg = self.regions.iloc[r]
            kwh = job["gpu_eff"] * KW_PER_GPU * reg["pue"] * dur    # energy used
            kg = kwh * reg["carbon_g_per_kwh"] / 1000               # carbon emitted
            transfer = 0.0 if r == int(job["home"]) else job["data_gb"] * TRANSFER_USD_PER_GB
            money = (int(job["gpu_units"]) * dur * reg["price_per_gpu_hr"]
                     + kwh * reg["elec_price_per_kwh"] + transfer)
            for s in range(arrival, last_start + 1):
                opts.append(dict(r=r, s=s, money=money, kg=kg, kwh=kwh, wait=s - arrival))
        return opts


def score(o, w_cost=1.0, w_carbon=CARBON_PRICE, w_wait=WAIT_PENALTY):
    return w_cost * o["money"] + w_carbon * o["kg"] + w_wait * o["wait"]


if __name__ == "__main__":
    from jobs import load_trace, sample_jobs
    p = Problem(sample_jobs(load_trace(), n=300, seed=0))
    j = 0
    job = p.jobs.iloc[j]
    print(f"job {j}: {int(job['gpu_units'])} GPU, {int(job['dur'])} hours, home region = {p.regions.iloc[int(job['home'])]['region']}")
    print("\nwhat running it right away would look like in each region:")
    for o in [o for o in p.options(j) if o["wait"] == 0]:
        name = p.regions.iloc[o["r"]]["region"]
        print(f"  {name:12s} cost ${o['money']:6.2f}   carbon {o['kg']:5.2f} kg   energy {o['kwh']:5.2f} kWh   score {score(o):6.2f}")