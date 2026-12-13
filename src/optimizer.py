# the optimizer: Instead of handling jobs one at a time, it looks at all
# jobs together and finds the best overall plan 
import numpy as np
import cvxpy as cp
import scipy.sparse as sp
from jobs import HORIZON
from model import score, DROP_PENALTY, CARBON_PRICE


def run_milp(p, w_carbon=CARBON_PRICE, time_limit=180):
    opts, coef, job_of = [], [], []      # one entry per (job, region, start hour) option
    rows, cols, vals = [], [], []        # for the capacity table
    k = 0
    for j in range(len(p.jobs)):
        job = p.jobs.iloc[j]
        gpus, dur = int(job["gpu_units"]), int(job["dur"])
        for o in p.options(j):
            opts.append(o)
            job_of.append(j)
            # picking an option costs its score, but saves us the penalty for dropping the job
            coef.append(score(o, w_carbon=w_carbon) - DROP_PENALTY)
            # this option uses `gpus` GPUs in region r for every hour it runs
            for t in range(o["s"], o["s"] + dur):
                rows.append(o["r"] * HORIZON + t)
                cols.append(k)
                vals.append(gpus)
            k += 1
    n = k

    # usage[(region, hour), option] = GPUs that option uses at that moment
    usage = sp.csr_matrix((vals, (rows, cols)), shape=(p.R * HORIZON, n))
    # picks[job, option] = 1 if the option belongs to that job
    picks = sp.csr_matrix((np.ones(n), (job_of, np.arange(n))), shape=(len(p.jobs), n))
    capacity = np.repeat(p.cap, HORIZON)       # GPU limit for each (region, hour)

    x = cp.Variable(n, boolean=True)           # x[i] = 1 means "use option i"
    problem = cp.Problem(
        cp.Minimize(np.array(coef) @ x),       # make the total score as small as possible
        [usage @ x <= capacity,                # never exceed any region's GPUs at any hour
         picks @ x <= 1],                      # each job gets at most one option
    )
    problem.solve(solver=cp.HIGHS, time_limit=time_limit, mip_rel_gap=0.01)
    print(f"Solver status: {problem.status}", flush=True)

    plan = {}
    if x.value is not None:
        for i in np.where(x.value > 0.5)[0]:
            plan[job_of[i]] = opts[i]
    return plan


if __name__ == "__main__":
    import time
    import pandas as pd
    from jobs import load_trace, sample_jobs
    from model import Problem
    from baselines import run_greedy
    from metrics import summarize

    p = Problem(sample_jobs(load_trace(), n=300, seed=0))
    t0 = time.time()
    plan = run_milp(p)
    print(f"optimizer finished in {time.time() - t0:.1f} seconds\n")

    rows = []
    for name, pl in [("greedy_balanced", run_greedy(p, "greedy_balanced")), ("optimizer", plan)]:
        row = summarize(p, pl)
        row["strategy"] = name
        rows.append(row)
    print(pd.DataFrame(rows).set_index("strategy").to_string())