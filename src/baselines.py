# the simple schedulers: they handle jobs one at a time in the order
# the jobs arrive, with no idea what jobs are coming next
import numpy as np
from jobs import HORIZON
from model import score


def fits(usage, o, gpus, dur, cap):
    return (usage[o["r"], o["s"]:o["s"] + dur] + gpus <= cap[o["r"]]).all()


def run_greedy(p, policy, seed=0):
    rng = np.random.default_rng(seed)
    usage = np.zeros((p.R, HORIZON))   # GPUs in use: one row per region, one column per hour
    plan = {}                          # job number -> the option we chose

    for j in range(len(p.jobs)):
        job = p.jobs.iloc[j]
        gpus, dur = int(job["gpu_units"]), int(job["dur"])

        # every (region, start) option that still has room
        feasible = [o for o in p.options(j) if fits(usage, o, gpus, dur, p.cap)]
        if not feasible:
            continue                   # nothing fits, so this job gets rejected

        # per region, keep only the earliest start that fits
        earliest = {}
        for o in feasible:
            if o["r"] not in earliest or o["s"] < earliest[o["r"]]["s"]:
                earliest[o["r"]] = o
        cands = list(earliest.values())

        if policy == "random":
            o = cands[rng.integers(len(cands))]
        elif policy == "nearest":
            o = min(cands, key=lambda c: (p.dist[int(job["home"]), c["r"]], c["s"]))
        elif policy == "cost_first":
            o = min(cands, key=lambda c: c["money"])
        elif policy == "carbon_first":
            o = min(cands, key=lambda c: c["kg"])
        elif policy == "greedy_balanced":
            o = min(feasible, key=score)    # same score the optimizer uses, but one job at a time
        else:
            raise ValueError(policy)

        usage[o["r"], o["s"]:o["s"] + dur] += gpus   # reserve the GPUs
        plan[j] = o
    return plan