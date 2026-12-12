# turn a finished schedule into a few simple numbers
import numpy as np
from jobs import HORIZON

def summarize(p, plan):
    n = len(p.jobs)
    kg = sum(o["kg"] for o in plan.values())
    money = sum(o["money"] for o in plan.values())
    waits = [o["wait"] for o in plan.values()]
    used = sum(int(p.jobs.iloc[j]["gpu_units"]) * int(p.jobs.iloc[j]["dur"]) for j in plan)
    return dict(
        scheduled_pct=round(100 * len(plan) / n, 1),            # % of jobs that got a slot
        carbon_kg=round(kg, 1),
        cost_usd=round(money, 1),
        avg_wait_h=round(float(np.mean(waits)), 2) if waits else 0.0,
        gpu_used_pct=round(100 * used / (p.cap.sum() * HORIZON), 1),   # how full the GPUs were
    )