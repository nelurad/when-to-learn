"""Overnight additions, each resumable from its jsonl:
  A. robustness of the oracle's fixed split: burst share {0.25, 0.75} at a 5% window, and windows
     {2.5%, 10%} at share 0.5; CIFAR-10/100, frozen features, ER, 5% budget, abrupt, test seeds 0-9
     (paired with the saved evenly spaced runs, same seeds).
  B. the Proposition-3 controller ("theory"): tuned on validation seeds (CIFAR: 100-102 by anytime
     accuracy, as every other schedule was; news: 100-101 by near-future accuracy), then tested on
     seeds 0-9: CIFAR-10/100 ER at 2/5/10%, abrupt and gradual; news at 2/5%.
Usage: python run_overnight.py A|Btune|Btest|newstune|newstest"""
import sys, os, json, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import when_cifar as WC
import when_news as WN

# thresholds on the fast/slow loss ratio minus one; chosen after a diagnostic on validation stream seed 100
# (peaks of 3.5-5.7 at CIFAR switches; 99th percentile 1.2-1.4 elsewhere on CIFAR and 1.8 on news)
GRID = [dict(thr=t, kq=k, Pp=p) for t in (1.0, 2.0, 3.0) for k in (0.5, 2.0, 8.0) for p in (2000, 8000)]
RHOS = (0.02, 0.05, 0.10)


def one(cfg):
    try:
        r = (WN.run(cfg) if cfg.get("name") == "news" else WC.run(cfg))
        for k in ("curve", "task_curve", "online_curve", "nf_curve"):
            if k in r and cfg.get("split") == "val":
                r.pop(k)
        return dict(r, tag=cfg.get("tag", ""))
    except Exception as e:
        return dict(error=repr(e), cfg={k: v for k, v in cfg.items()})


def done_keys(path, keyf):
    s = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                s.add(keyf(r))
    return s


def run_jobs(jobs, path, keyf, procs=2):
    have = done_keys(path, keyf)
    jobs = [j for j in jobs if keyf(j) not in have]
    print(path, "to do:", len(jobs), flush=True)
    t0 = time.time()
    with Pool(procs) as pool, open(path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(one, jobs)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 20 == 0:
                print(i, f"{time.time() - t0:.0f}s", flush=True)


def ckey(r):
    return (r.get("name"), r.get("sched"), round(float(r.get("rho", 0)), 3), r.get("seed"), bool(r.get("gradual", False)),
            round(float(r.get("burst_share", 0.5)), 3), round(float(r.get("W_frac", 0.05)), 4),
            r.get("thr"), r.get("kq"), r.get("Pp"), r.get("split"))


def part_A():
    jobs = []
    for name in ("cifar10", "cifar100"):
        t = json.load(open(f"icml/tuned_{name}.json"))[f"{name}|er|0.05"]
        for share, wf in ((0.25, 0.05), (0.75, 0.05), (0.5, 0.025), (0.5, 0.10)):
            for seed in range(10):
                jobs.append(dict(name=name, learner="feat", content="er", sched="oracle", rho=0.05, lr=t["lr"], seed=seed,
                                 split="test", gradual=False, noise=0.0, burst_share=share, W_frac=wf))
    run_jobs(jobs, "icml/runs_oracle_split.jsonl", ckey)


def part_B_tune():
    jobs = []
    for name in ("cifar10", "cifar100"):
        tun = json.load(open(f"icml/tuned_{name}.json"))
        for rho in RHOS:
            lr = tun[f"{name}|er|{rho}"]["lr"]
            for g in GRID:
                for seed in (100, 101, 102):
                    jobs.append(dict(name=name, learner="feat", content="er", sched="theory", rho=rho, lr=lr, seed=seed,
                                     split="val", gradual=False, noise=0.0, **g))
    run_jobs(jobs, "icml/tune_theory_cifar.jsonl", ckey)
    rs = [json.loads(l) for l in open("icml/tune_theory_cifar.jsonl") if "error" not in l]
    tuned = {}
    for name in ("cifar10", "cifar100"):
        for rho in RHOS:
            best = None
            for g in GRID:
                sel = [r for r in rs if r["name"] == name and abs(r["rho"] - rho) < 1e-9 and all(r[k] == v for k, v in g.items())]
                if len(sel) < 3:
                    continue
                acc = float(np.mean([r["anytime"] for r in sel])); spend = float(np.mean([r["writes"] / r["B"] for r in sel]))
                if spend < 0.98:
                    continue
                if best is None or acc > best[0]:
                    best = (acc, g, spend)
            tuned[f"{name}|er|{rho}"] = dict(best[1], val_anytime=best[0], spend=best[2])
    json.dump(tuned, open("icml/tuned_theory_cifar.json", "w"), indent=1)
    print(json.dumps(tuned, indent=1))


def part_B_test():
    tuned = json.load(open("icml/tuned_theory_cifar.json"))
    jobs = []
    for name in ("cifar10", "cifar100"):
        tun = json.load(open(f"icml/tuned_{name}.json"))
        for rho in RHOS:
            g = {k: v for k, v in tuned[f"{name}|er|{rho}"].items() if k in ("thr", "kq", "Pp")}
            for gradual in (False, True):
                for seed in range(10):
                    jobs.append(dict(name=name, learner="feat", content="er", sched="theory", rho=rho,
                                     lr=tun[f"{name}|er|{rho}"]["lr"], seed=seed, split="test", gradual=gradual, noise=0.0, **g))
    run_jobs(jobs, "icml/test_runs_theory_cifar.jsonl", ckey)


def part_news_tune():
    tun = json.load(open("icml/tuned_news.json"))
    jobs = [dict(name="news", sched="theory", rho=rho, lr=tun[str(rho)]["lr"], seed=s, split="val", **g)
            for rho in (0.02, 0.05) for g in GRID for s in (100, 101)]
    run_jobs(jobs, "icml/tune_theory_news.jsonl", ckey)
    rs = [json.loads(l) for l in open("icml/tune_theory_news.jsonl") if "error" not in l]
    tuned = {}
    for rho in (0.02, 0.05):
        best = None
        for g in GRID:
            sel = [r for r in rs if abs(r["rho"] - rho) < 1e-9 and all(r[k] == v for k, v in g.items())]
            if len(sel) < 2:
                continue
            acc = float(np.mean([r["near_future"] for r in sel])); spend = float(np.mean([r["writes"] / r["B"] for r in sel]))
            if spend < 0.98:
                continue
            if best is None or acc > best[0]:
                best = (acc, g, spend)
        tuned[str(rho)] = dict(best[1], val_near_future=best[0], spend=best[2])
    json.dump(tuned, open("icml/tuned_theory_news.json", "w"), indent=1)
    print(json.dumps(tuned, indent=1))


def part_news_test():
    tuned = json.load(open("icml/tuned_theory_news.json")); tun = json.load(open("icml/tuned_news.json"))
    jobs = [dict(name="news", sched="theory", rho=rho, lr=tun[str(rho)]["lr"], seed=s, split="test",
                 **{k: v for k, v in tuned[str(rho)].items() if k in ("thr", "kq", "Pp")})
            for rho in (0.02, 0.05) for s in range(10)]
    run_jobs(jobs, "icml/test_runs_theory_news.jsonl", ckey)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        dict(A=part_A, Btune=part_B_tune, Btest=part_B_test, newstune=part_news_tune, newstest=part_news_test)[part]()
