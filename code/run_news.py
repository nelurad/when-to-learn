"""Tuning (2012-2013 stream, seeds 100-101) then test (2014-2017 stream, seeds 0-9) on HuffPost news.
Selection metric: near-future accuracy (the primary measure, fixed before any test run).
Writes icml/tuned_news.json, icml/tune_runs_news.json and icml/test_runs_news.jsonl (resumable)."""
import sys, os, json, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import when_news as N

RHOS = (0.02, 0.05)
LRS = (0.01, 0.03, 0.1)
TSEEDS = (100, 101)
GRID = {"ctrl": [dict(thr=t, bank_steps=b) for t in (0.5, 2.0, 5.0) for b in (2000, 8000)],
        "bayes": [dict(kappa=k, pthr=p) for k in (3.0, 10.0, 30.0) for p in (0.5, 0.9)],
        "rccda": [dict(V=v, Kd=0.0) for v in (10.0, 100.0, 1000.0)],
        "lrboost": [dict(boost=b) for b in (2.0, 4.0, 8.0)]}
SCHEDS = ("uniform", "random", "oracle", "lrboost", "ctrl", "bayes", "rccda")


def one(cfg):
    try:
        return N.run(cfg)
    except Exception as e:
        return dict(error=repr(e), **{k: cfg.get(k) for k in ("sched", "rho", "seed", "split")})


def tune(pool):
    runs = []; tuned = {}
    for rho in RHOS:
        rs = pool.map(one, [dict(sched="uniform", rho=rho, lr=lr, seed=s, split="val") for lr in LRS for s in TSEEDS])
        runs += rs
        sc = {lr: np.mean([r["near_future"] for r in rs if r.get("lr") == lr]) for lr in LRS}
        lr = max(sc, key=sc.get); ent = {"lr": lr}
        jobs = [dict(sched=s, rho=rho, lr=lr, seed=sd, split="val", **p) for s, ps in GRID.items() for p in ps for sd in TSEEDS]
        rs2 = pool.map(one, jobs); runs += rs2
        for s, ps in GRID.items():
            best = None
            for p in ps:
                r = [x for x in rs2 if x.get("sched") == s and all(x.get(k) == v for k, v in p.items())]
                if not r or any("error" in x for x in r):
                    continue
                spend = np.mean([x["writes"] / x["B"] for x in r]); acc = np.mean([x["near_future"] for x in r])
                if s == "rccda" and spend < 0.9:
                    continue
                if best is None or acc > best[0]:
                    best = (acc, p, spend)
            ent[s] = None if best is None else dict(best[1], val_near_future=best[0], spend=best[2])
        tuned[str(rho)] = ent
        print("tuned", rho, json.dumps(ent), flush=True)
    json.dump([{k: v for k, v in r.items() if k not in ("online_curve", "nf_curve")} for r in runs], open("icml/tune_runs_news.json", "w"))
    json.dump(tuned, open("icml/tuned_news.json", "w"), indent=1)
    return tuned


def test(pool, tuned):
    path = "icml/test_runs_news.jsonl"
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                done.add((r["sched"], r["rho"], r["seed"]))
    jobs = []
    for rho in RHOS:
        t = tuned[str(rho)]
        for s in SCHEDS:
            extra = {k: v for k, v in (t.get(s) or {}).items() if k not in ("val_near_future", "spend")}
            for seed in range(10):
                if (s, rho, seed) not in done:
                    jobs.append(dict(sched=s, rho=rho, lr=t["lr"], seed=seed, split="test", **extra))
    print("test runs to do:", len(jobs), flush=True)
    with open(path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(one, jobs)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 20 == 0:
                print(i, flush=True)


def main():
    with Pool(2) as pool:
        t0 = time.time()
        tuned = json.load(open("icml/tuned_news.json")) if os.path.exists("icml/tuned_news.json") else tune(pool)
        print("tuning", f"{time.time()-t0:.0f}s", flush=True)
        test(pool, tuned)
        print("total", f"{time.time()-t0:.0f}s", flush=True)
