# run all strategies on light / medium / heavy workloads, several random
# job samples each, then average the results and draw a chart
# Usage:  python src/run_experiments.py            (3 samples per load)
#         python src/run_experiments.py --seeds 1  (faster, for testing)
import os
import time
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # draw charts to a file, no pop-up window
import matplotlib.pyplot as plt

from jobs import load_trace, sample_jobs
from model import Problem
from baselines import run_greedy
from optimizer import run_milp
from metrics import summarize

STRATEGIES = ["random", "nearest", "cost_first", "carbon_first", "greedy_balanced", "optimizer"]
LOADS = {"light": 150, "medium": 300, "heavy": 450}    # how many jobs compete for the same GPUs
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results", os.environ.get("GC_TAG", ""))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    n_seeds = ap.parse_args().seeds
    os.makedirs(RESULTS, exist_ok=True)

    trace = load_trace()
    rows = []
    for load, n_jobs in LOADS.items():
        for seed in range(n_seeds):
            p = Problem(sample_jobs(trace, n=n_jobs, seed=seed))
            for strat in STRATEGIES:
                plan = run_milp(p) if strat == "optimizer" else run_greedy(p, strat, seed)
                m = summarize(p, plan)
                done = max(round(m["scheduled_pct"] / 100 * len(p.jobs)), 1)   # jobs that actually ran
                m["carbon_kg_per_job"] = m["carbon_kg"] / done
                m["cost_usd_per_job"] = m["cost_usd"] / done
                m.update(load=load, seed=seed, strategy=strat)
                rows.append(m)
            print(f"finished load={load} seed={seed}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "raw_results.csv"), index=False)

    # average over the random samples
    summary = df.groupby(["load", "strategy"]).mean(numeric_only=True).drop(columns="seed").round(2)
    summary.to_csv(os.path.join(RESULTS, "summary.csv"))
    print()
    print(summary[["scheduled_pct", "avg_wait_h", "gpu_used_pct", "carbon_kg_per_job", "cost_usd_per_job"]].to_string())

    # chart: one panel per measurement, bars grouped by load
    panels = [("scheduled_pct", "Jobs scheduled (%)"),
              ("avg_wait_h", "Average wait (hours)"),
              ("cost_usd_per_job", "Cost per scheduled job ($)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    order = list(LOADS)
    for ax, (col, title) in zip(axes, panels):
        table = summary[col].unstack("strategy")[STRATEGIES].loc[order]
        table.plot.bar(ax=ax, legend=False, rot=0)
        ax.set_title(title)
        ax.set_xlabel("workload")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "comparison.png"), dpi=150)
    print("\nsaved results/summary.csv and results/comparison.png")