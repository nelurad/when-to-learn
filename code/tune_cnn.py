"""Tuning for the from-scratch CNN on Split CIFAR-10 (ER, 5% budget), validation seeds 100-102.
Same procedure as tune.py, with a smaller grid because each run takes about a minute:
step 1 picks the learning rate on the uniform schedule; step 2 picks each schedule's settings
at that learning rate (RCCDA must spend at least 90% of the budget).
Writes icml/tune_runs_cifar10_cnn.json and icml/tuned_cifar10_cnn.json."""
import sys, os, json, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import when_cifar as W

SEEDS = (100, 101, 102)
LRS = (0.01, 0.03, 0.1)
EVAL = 3000
GRID = {
    "ctrl": [dict(thr=t, bank_steps=8000) for t in (0.5, 2.0, 5.0)],
    "bayes": [dict(kappa=k, pthr=0.9) for k in (3.0, 10.0, 30.0)],
    "rccda": [dict(V=v, Kd=0.0) for v in (10.0, 100.0, 1000.0)],
    "lrboost": [dict(boost=b) for b in (2.0, 4.0)],
}
BASE = dict(name="cifar10", learner="cnn", content="er", rho=0.05, split="val", eval_every=EVAL)


def one(cfg):
    try:
        return W.run(cfg)
    except Exception as e:
        return dict(error=repr(e), sched=cfg["sched"], seed=cfg["seed"])


def main():
    runs = []
    with Pool(2) as pool:
        t0 = time.time()
        runs += pool.map(one, [dict(BASE, sched="uniform", lr=lr, seed=s) for lr in LRS for s in SEEDS])
        sc = {lr: np.mean([r["anytime"] for r in runs if r.get("lr") == lr]) for lr in LRS}
        lr = max(sc, key=sc.get)
        print("lr scores", {k: round(v, 4) for k, v in sc.items()}, "->", lr, f"{time.time()-t0:.0f}s", flush=True)
        jobs = [dict(BASE, sched=s, lr=lr, seed=sd, **p) for s, ps in GRID.items() for p in ps for sd in SEEDS]
        runs += pool.map(one, jobs)
        print("schedule tuning", len(jobs), "runs", f"{time.time()-t0:.0f}s", flush=True)
    slim = [{k: v for k, v in r.items() if k not in ("curve", "online_curve")} for r in runs]
    json.dump(slim, open("icml/tune_runs_cifar10_cnn.json", "w"))
    ent = {"lr": lr, "eval_every": EVAL}
    for s, ps in GRID.items():
        best = None
        for p in ps:
            rs = [r for r in slim if r.get("sched") == s and r.get("lr") == lr and all(r.get(k) == v for k, v in p.items())]
            if not rs or any("error" in r for r in rs):
                continue
            spend = np.mean([r["writes"] / r["B"] for r in rs]); acc = np.mean([r["anytime"] for r in rs])
            if s == "rccda" and spend < 0.9:
                continue
            if best is None or acc > best[0]:
                best = (acc, p, spend)
        ent[s] = None if best is None else dict(best[1], val_anytime=best[0], spend=best[2])
    tuned = {"cifar10|er|0.05": ent}
    json.dump(tuned, open("icml/tuned_cifar10_cnn.json", "w"), indent=1)
    return tuned
