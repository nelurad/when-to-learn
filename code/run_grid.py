"""Test grid on seeds 0-9 with settings tuned on validation seeds (icml/tuned_<dataset>[_<learner>].json).
Feature learner: abrupt and gradual streams; budgets 2, 5, 10%; content rules ER and DER++; plus
abrupt streams with 20% label noise at a 5% budget (ER).
CNN learner (Split CIFAR-10 only): ER at a 5% budget, abrupt and gradual, test seeds 0-5
(each run takes over a minute on CPU).
Results are appended to icml/test_runs_<dataset>_<tag>.jsonl, one JSON line per run, so a restart
resumes where it stopped."""
import sys, os, json
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import when_cifar as W

SCHEDS = ("uniform", "random", "oracle", "lrboost", "ctrl", "bayes", "rccda")
SEEDS = tuple(range(10))


def cfgs(name, learner="feat", seeds=SEEDS):
    if learner == "feat":
        tuned = json.load(open(f"icml/tuned_{name}.json"))
        conds = [(g, 0.0, c, r) for g in (False, True) for c in ("er", "derpp") for r in (0.02, 0.05, 0.10)]
        conds += [(False, 0.2, "er", 0.05)]
    else:
        tuned = json.load(open(f"icml/tuned_{name}_{learner}.json"))
        conds = [(g, 0.0, "er", 0.05) for g in (False, True)]
    out = []
    for gradual, noise, content, rho in conds:
        t = tuned[f"{name}|{content}|{rho}"]
        for s in SCHEDS:
            extra = {k: v for k, v in (t.get(s) or {}).items() if k not in ("val_anytime", "spend")}
            for seed in seeds:
                out.append(dict(name=name, learner=learner, content=content, rho=rho, lr=t["lr"], sched=s, seed=seed,
                                split="test", gradual=gradual, noise=noise,
                                eval_every=t.get("eval_every", 1000),
                                **({"eval_n": 5000} if learner == "cnn" else {}), **extra))
    return out


def key(c):
    return (c["name"], c.get("learner", "feat"), c["content"], c["rho"], c["sched"], c["seed"],
            bool(c["gradual"]), float(c["noise"]))


def one(cfg):
    try:
        r = W.run(cfg)
    except Exception as e:
        r = dict(error=repr(e), **{k: cfg[k] for k in ("name", "learner", "content", "rho", "sched", "seed", "gradual", "noise")})
    return r


def main(name, learner="feat", tag="v2", procs=2, seeds=SEEDS):
    path = f"icml/test_runs_{name}_{learner}_{tag}.jsonl"
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut short by a stop
            if "error" not in r:
                done.add(key(r))
    todo = [c for c in cfgs(name, learner, seeds) if key(c) not in done]
    print(name, learner, "runs to do:", len(todo), flush=True)
    with Pool(procs) as pool, open(path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(one, todo)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 50 == 0:
                print(i, flush=True)
