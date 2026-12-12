# run every simple scheduler on the same jobs and print a comparison
import pandas as pd
from jobs import load_trace, sample_jobs
from model import Problem
from baselines import run_greedy
from metrics import summarize

POLICIES = ["random", "nearest", "cost_first", "carbon_first", "greedy_balanced"]

if __name__ == "__main__":
    p = Problem(sample_jobs(load_trace(), n=300, seed=0))
    print("jobs:", len(p.jobs), "\n")
    rows = []
    for policy in POLICIES:
        row = summarize(p, run_greedy(p, policy))
        row["strategy"] = policy
        rows.append(row)
    print(pd.DataFrame(rows).set_index("strategy").to_string())