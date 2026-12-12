# what happens when we make carbon more or less expensive?
# re-run the optimizer with different "carbon prices" ($ per kg of CO2) and
# plot cost vs carbon. Cheap carbon -> optimizer ignores it. Pricey carbon ->
# it pays more in dollars to run in cleaner regions
# Usage: python src/run_sweep.py          (2 job samples per price)
import os
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jobs import load_trace, sample_jobs
from model import Problem
from baselines import run_greedy
from optimizer import run_milp
from metrics import summarize

CARBON_PRICES = [0, 0.2, 1, 5, 20, 100]     # $ per kg CO2 (0.2 is our default)
N_JOBS = 300                                 # medium workload
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def per_job(p, plan):
    m = summarize(p, plan)
    done = max(round(m["scheduled_pct"] / 100 * len(p.jobs)), 1)
    return dict(scheduled_pct=m["scheduled_pct"], carbon_per_job=m["carbon_kg"] / done,
                cost_per_job=m["cost_usd"] / done)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    n_seeds = ap.parse_args().seeds
    os.makedirs(RESULTS, exist_ok=True)

    trace = load_trace()
    rows = []
    for seed in range(n_seeds):
        p = Problem(sample_jobs(trace, n=N_JOBS, seed=seed))
        for price in CARBON_PRICES:
            r = per_job(p, run_milp(p, w_carbon=price))
            r.update(kind="optimizer", label=f"${price}/kg", seed=seed)
            rows.append(r)
            print(f"seed={seed} carbon price={price} done", flush=True)
        for policy in ["cost_first", "carbon_first", "greedy_balanced"]:
            r = per_job(p, run_greedy(p, policy, seed))
            r.update(kind="simple rule", label=policy, seed=seed)
            rows.append(r)

    df = pd.DataFrame(rows)
    summary = df.groupby(["kind", "label"], sort=False).mean(numeric_only=True).drop(columns="seed").round(3)
    summary.to_csv(os.path.join(RESULTS, "carbon_price_sweep.csv"))
    print()
    print(summary.to_string())

    # chart: each dot is one strategy. Further left = cheaper, further down = cleaner.
    fig, ax = plt.subplots(figsize=(7, 5))
    opt = summary.loc["optimizer"]
    ax.plot(opt.cost_per_job, opt.carbon_per_job, "o-", label="optimizer (carbon price varies)")
    for label, row in opt.iterrows():
        ax.annotate(label, (row.cost_per_job, row.carbon_per_job), textcoords="offset points", xytext=(5, 5), fontsize=8)
    simple = summary.loc["simple rule"]
    ax.scatter(simple.cost_per_job, simple.carbon_per_job, marker="s", color="gray", label="simple rules")
    for label, row in simple.iterrows():
        ax.annotate(label, (row.cost_per_job, row.carbon_per_job), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax.set_xlabel("cost per scheduled job ($)")
    ax.set_ylabel("carbon per scheduled job (kg CO2)")
    ax.set_title("Cost vs carbon trade-off (medium workload)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "carbon_tradeoff.png"), dpi=150)
    print("\nsaved results/carbon_price_sweep.csv and results/carbon_tradeoff.png")