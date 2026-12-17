"""Statistics for "When to learn" from the saved test runs.

For every condition (dataset, learner, stream, noise, content rule, budget) and every schedule,
the paired difference from the uniform schedule over the 10 test seeds, in percentage points,
for three metrics: anytime accuracy (primary), online accuracy over the first 20% of each task
after a switch (secondary, added after the first CIFAR-10 results), and final accuracy.
Two-sided paired t-tests; Holm correction within each (dataset, learner, metric) family.
Also: burst vs learning-rate boost, and the share of the oracle's gain each controller recovers.
Writes icml/stats_<tag>.csv and returns the table."""
import json, os, glob
import numpy as np, pandas as pd
from scipy import stats

SCHEDS = ["random", "oracle", "lrboost", "ctrl", "bayes", "rccda"]
METRICS = {"anytime": "anytime", "online_post": "online_post", "online": "online", "final": "final"}
KEY = ["name", "learner", "gradual", "noise", "content", "rho"]


def load(paths):
    rows = []
    for p in paths:
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r:
                continue
            r.pop("curve", None)
            rows.append(r)
    d = pd.DataFrame(rows)
    d["learner"] = d.get("learner", "feat")
    return d.drop_duplicates(KEY + ["sched", "seed"], keep="last")


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def paired(d):
    out = []
    for k, s in d.groupby(KEY):
        u = s[s.sched == "uniform"].set_index("seed")
        for sch in SCHEDS + ["oracle_vs_lrboost"]:
            if sch == "oracle_vs_lrboost":
                a = s[s.sched == "oracle"].set_index("seed"); b = s[s.sched == "lrboost"].set_index("seed")
            else:
                a = s[s.sched == sch].set_index("seed"); b = u
            for m in METRICS:
                if m not in a or m not in b:
                    continue
                x = ((a[m] - b[m]) * 100).dropna()
                if len(x) < 5:
                    continue
                t = stats.ttest_1samp(x, 0)
                out.append(dict(zip(KEY, k), sched=sch, metric=m, n=len(x), diff=x.mean(),
                                se=x.std(ddof=1) / np.sqrt(len(x)), p=t.pvalue,
                                base=b[m].mean() * 100))
    o = pd.DataFrame(out)
    o["p_holm"] = np.nan
    for _, idx in o.groupby(["name", "learner", "metric"]).groups.items():
        o.loc[idx, "p_holm"] = holm(o.loc[idx, "p"].values)
    return o


def recovered(o):
    """Share of the oracle's gain over uniform that each controller recovers, per condition where
    the oracle's gain is significant (Holm)."""
    rows = []
    for k, s in o[o.metric.isin(["anytime", "online_post"])].groupby(KEY + ["metric"]):
        orc = s[s.sched == "oracle"]
        if orc.empty or orc.p_holm.iloc[0] >= 0.05 or orc["diff"].iloc[0] <= 0:
            continue
        for sch in ("ctrl", "bayes", "rccda"):
            c = s[s.sched == sch]
            if len(c):
                rows.append(dict(zip(KEY + ["metric"], k), sched=sch, share=c["diff"].iloc[0] / orc["diff"].iloc[0]))
    return pd.DataFrame(rows)


def main(tag="v2"):
    paths = sorted(glob.glob(f"icml/test_runs_*_{tag}.jsonl"))
    d = load(paths)
    o = paired(d)
    o.to_csv(f"icml/stats_{tag}.csv", index=False)
    return d, o
