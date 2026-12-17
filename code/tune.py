"""Tuning on validation seeds 100-102 (abrupt streams, no label noise).
Step 1: one learning rate per (dataset, content rule, budget), chosen on the uniform schedule.
Step 2: at that learning rate, each schedule's own settings. RCCDA settings must spend at least
90% of the budget to be eligible. Writes icml/tune_runs.json and icml/tuned.json."""
import sys, os, json, itertools, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import when_cifar as W

SEEDS = (100, 101, 102)
LRS = (0.01, 0.03, 0.1)
GRID = {
    "ctrl": [dict(thr=t, bank_steps=b) for t in (0.5, 2.0, 5.0) for b in (2000, 8000)],
    "bayes": [dict(kappa=k, pthr=p) for k in (3.0, 10.0, 30.0) for p in (0.5, 0.9)],
    "rccda": [dict(V=v, Kd=kd) for v in (1.0, 10.0, 100.0, 1000.0) for kd in (0.0, 1.0)],
    "lrboost": [dict(boost=b) for b in (2.0, 4.0, 8.0)],
}


def one(cfg):
    try:
        return W.run(cfg)
    except Exception as e:
        return dict(error=repr(e), **{k: cfg[k] for k in ("name", "sched", "rho", "seed")})


def main(names, rhos, contents, out="icml/tune_runs.json"):
    base = [dict(name=n, learner="feat", content=c, rho=r, split="val") for n in names for c in contents for r in rhos]
    runs = []
    with Pool(2) as pool:
        jobs = [dict(b, sched="uniform", lr=lr, seed=s) for b in base for lr in LRS for s in SEEDS]
        runs += pool.map(one, jobs)
        best_lr = {}
        for b in base:
            key = (b["name"], b["content"], b["rho"])
            sc = {lr: np.mean([r["anytime"] for r in runs if r.get("sched") == "uniform" and (r["name"], r["content"], r["rho"], r["lr"]) == key + (lr,)]) for lr in LRS}
            best_lr[key] = max(sc, key=sc.get)
        jobs = [dict(b, sched=s, lr=best_lr[(b["name"], b["content"], b["rho"])], seed=sd, **p)
                for b in base for s, ps in GRID.items() for p in ps for sd in SEEDS]
        t0 = time.time()
        runs += pool.map(one, jobs)
        print("schedule tuning", len(jobs), "runs", f"{time.time()-t0:.0f}s", flush=True)
    slim = [{k: v for k, v in r.items() if k != "curve"} for r in runs]
    json.dump(slim, open(out, "w"))
    tuned = {}
    for b in base:
        key = (b["name"], b["content"], b["rho"]); lr = best_lr[key]
        ent = {"lr": lr}
        for s, ps in GRID.items():
            best = None
            for p in ps:
                rs = [r for r in slim if r.get("sched") == s and (r["name"], r["content"], r["rho"]) == key
                      and all(r.get(k) == v for k, v in p.items())]
                if not rs or any("error" in r for r in rs):
                    continue
                spend = np.mean([r["writes"] / r["B"] for r in rs]); acc = np.mean([r["anytime"] for r in rs])
                if s == "rccda" and spend < 0.9:
                    continue
                if best is None or acc > best[0]:
                    best = (acc, p, spend)
            ent[s] = None if best is None else dict(best[1], val_anytime=best[0], spend=best[2])
        tuned["|".join(map(str, key))] = ent
    json.dump(tuned, open("icml/tuned.json", "w"), indent=1)
    return tuned
