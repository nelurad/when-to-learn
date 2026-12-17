"""Stats for the overnight runs (paired by seed against the saved evenly spaced and oracle runs; Holm
within each dataset x measure family). Writes stats_overnight.csv and paper/results_overnight.tex."""
import json, os
import numpy as np, pandas as pd
from scipy import stats


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


def load(path):
    return [json.loads(l) for l in open(path) if l.strip() and '"error"' not in l] if os.path.exists(path) else []


def frame(rs, extra=()):
    keys = ("name", "sched", "rho", "seed", "gradual", "online", "online_post", "anytime", "final", "new_acc", "old_acc",
            "near_future", "writes", "B", "burst_share", "W_frac") + tuple(extra)
    return pd.DataFrame([{k: r.get(k) for k in keys} for r in rs])


def paired(a, b, col):
    m = a.merge(b, on="seed", suffixes=("_a", "_b"))
    d = (m[f"{col}_a"] - m[f"{col}_b"]) * 100
    t = stats.ttest_rel(m[f"{col}_a"], m[f"{col}_b"])
    se = d.std(ddof=1) / np.sqrt(len(d))
    return dict(n=len(d), mean=d.mean(), se=se, lo=d.mean() - stats.t.ppf(.975, len(d) - 1) * se,
                hi=d.mean() + stats.t.ppf(.975, len(d) - 1) * se, p=t.pvalue)


def main():
    out = []
    # saved baselines: v3 ER runs (have new/old acc) for CIFAR; news test runs
    base = {}
    for name in ("cifar10", "cifar100"):
        df = frame(load(f"icml/test_runs_{name}_feat_v3.jsonl")); base[name] = df
    news = frame(load("icml/test_runs_news.jsonl"))
    # A: oracle split robustness, abrupt ER 5%
    A = frame(load("icml/runs_oracle_split.jsonl"))
    for name in ("cifar10", "cifar100"):
        b = base[name]; uni = b[(b.sched == "uniform") & (b.rho == 0.05) & (~b.gradual)]
        orc = b[(b.sched == "oracle") & (b.rho == 0.05) & (~b.gradual)].assign(burst_share=0.5, W_frac=0.05)
        rows = []
        for (sh, wf), g in pd.concat([A[A.name == name], orc]).groupby(["burst_share", "W_frac"]):
            for col in ("online", "new_acc", "old_acc", "anytime"):
                rows.append(dict(part="A", name=name, variant=f"share{sh}_W{wf}", metric=col, vs="uniform", rho=0.05, gradual=False,
                                 **paired(g, uni, col)))
        for metric in ("online", "new_acc", "old_acc", "anytime"):
            fam = [r for r in rows if r["metric"] == metric]
            for r, q in zip(fam, holm([r["p"] for r in fam])):
                r["p_holm"] = q
        out += rows
    # B: theory controller on CIFAR vs uniform and vs oracle, all ER conditions
    Bt = frame(load("icml/test_runs_theory_cifar.jsonl"))
    for name in ("cifar10", "cifar100"):
        b = base[name]; th = Bt[Bt.name == name]
        for metric in ("online", "anytime", "new_acc", "old_acc", "final"):
            rows = []
            for rho in (0.02, 0.05, 0.10):
                for grad in (False, True):
                    g = th[(abs(th.rho - rho) < 1e-9) & (th.gradual == grad)]
                    if not len(g):
                        continue
                    for ref in ("uniform", "oracle", "ctrl"):
                        rf = b[(b.sched == ref) & (abs(b.rho - rho) < 1e-9) & (b.gradual == grad)]
                        rows.append(dict(part="B", name=name, variant="theory", metric=metric, vs=ref, rho=rho, gradual=grad,
                                         **paired(g, rf, metric)))
            for ref in ("uniform", "oracle", "ctrl"):
                fam = [r for r in rows if r["vs"] == ref]
                for r, q in zip(fam, holm([r["p"] for r in fam])):
                    r["p_holm"] = q
            out += rows
    Nt = frame(load("icml/test_runs_theory_news.jsonl"))
    for metric in ("near_future", "online"):
        rows = []
        for rho in (0.02, 0.05):
            g = Nt[abs(Nt.rho - rho) < 1e-9]
            if not len(g):
                continue
            for ref in ("uniform", "oracle", "ctrl"):
                rf = news[(news.sched == ref) & (abs(news.rho - rho) < 1e-9)]
                rows.append(dict(part="B", name="news", variant="theory", metric=metric, vs=ref, rho=rho, gradual=False,
                                 **paired(g, rf, metric)))
        for ref in ("uniform", "oracle", "ctrl"):
            fam = [r for r in rows if r["vs"] == ref]
            for r, q in zip(fam, holm([r["p"] for r in fam])):
                r["p_holm"] = q
        out += rows
    st = pd.DataFrame(out); st["sig"] = st.p_holm < 0.05
    st.to_csv("icml/stats_overnight.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    print(st[["part", "name", "variant", "metric", "vs", "rho", "gradual", "n", "mean", "lo", "hi", "p_holm", "sig"]].round(3).to_string())
    for nm, df in (("cifar", Bt), ("news", Nt)):
        if len(df):
            print(nm, "theory spend", (df.writes / df.B).round(3).describe()[["min", "mean"]].to_dict())
    return st


if __name__ == "__main__":
    main()
