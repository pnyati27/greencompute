# turn the raw Alibaba rows into a list of jobs we can schedule
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
TRACE = os.path.join(HERE, "..", "data", "raw", "openb_pod_list_default.csv")
REGIONS = os.environ.get("GC_REGIONS", os.path.join(HERE, "..", "data", "regions.csv"))

# ASSUMPTIONS
HORIZON = 72          # we simulate 72 hours
ARRIVAL_WINDOW = 48   # jobs show up in the first 48 hours, so they have time to finish
DURATION_SCALE = 20   # trace jobs are short (median ~9 min), so stretch them 20x to look like training jobs

def load_trace():
    df = pd.read_csv(TRACE)
    df = df[df["num_gpu"] >= 1].copy()                        

    # how much GPU the job really uses (a job can use half a GPU, e.g. gpu_milli=500)
    df["gpu_eff"] = df["num_gpu"] * df["gpu_milli"] / 1000
    # whole GPUs it reserves (round up, since you can't reserve half a card)
    df["gpu_units"] = np.ceil(df["gpu_eff"] - 1e-9).astype(int)
    # how long it ran, in hours (the file stores seconds)
    df["hours_raw"] = (df["deletion_time"] - df["creation_time"]) / 3600
    # memory in GB, used later as a rough "how much data would we move"
    df["data_gb"] = (df["memory_mib"] / 1024).clip(lower=1)
    # when it showed up, as a fraction of the whole trace (0 = start, 1 = end)
    df["t_rel"] = df["creation_time"] / df["creation_time"].max()

    return df[["gpu_eff", "gpu_units", "hours_raw", "data_gb", "t_rel"]].reset_index(drop=True)


def sample_jobs(trace, n, seed):
    regions = pd.read_csv(REGIONS)
    rng = np.random.default_rng(seed)

    jobs = trace.sample(n, random_state=seed).copy()           
    # squeeze the trace's arrival pattern into our 48-hour window
    jobs["arrival"] = np.floor(jobs["t_rel"] * ARRIVAL_WINDOW).astype(int)
    # stretch durations, then round up to whole hours between 1 and 24
    jobs["dur"] = np.ceil((jobs["hours_raw"] * DURATION_SCALE).clip(1, 24)).astype(int)
    # how many hours a job is allowed to wait before starting (assumption)
    jobs["slack"] = rng.integers(2, 25, size=n)
    # which region the user is "from" (assumption); used for transfer cost later
    jobs["home"] = rng.integers(0, len(regions), size=n)

    # a job bigger than our biggest region could never run, so drop it
    jobs = jobs[jobs["gpu_units"] <= regions["gpu_capacity"].max()]
    return jobs.sort_values("arrival").reset_index(drop=True)


if __name__ == "__main__":
    trace = load_trace()
    print("GPU jobs in the trace:", len(trace))

    jobs = sample_jobs(trace, n=300, seed=0)
    print("\n10 sample jobs:")
    print(jobs[["gpu_units", "dur", "arrival", "slack", "home"]].head(10).to_string())

    gpu_hours = (jobs["gpu_units"] * jobs["dur"]).sum()
    print("\ntotal GPU-hours requested:", gpu_hours)