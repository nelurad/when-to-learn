"""Paired, Holm-corrected stats for the HuffPost natural-drift runs (seeds as the unit).
Each schedule vs uniform, plus oracle vs lrboost, on near-future (primary) and online accuracy.
Holm families: one per (budget, metric). Writes icml/stats_news.csv and icml/paper/results_news.tex."""
import json, sys, os
import numpy as np, pandas as pd
from scipy import stats

RUNS = "icml/test_runs_news.jsonl"
COMP = [("random", "uniform"), ("oracle", "uniform"), ("lrboost", "uniform"), ("ctrl", "uniform"),
        ("bayes", "uniform"), ("rccda", "uniform"), ("oracle", "lrboost")]
TAG = {"random": "Rand", "oracle": "Orc", "lrboost": "Boost", "ctrl": "Ctrl", "bayes": "Bayes", "rccda": "Rccda"}


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


def main():
    rs = [json.loads(l) for l in open(RUNS) if l.strip()]
    rs = [r for r in rs if "error" not in r]
    df = pd.DataFrame([{k: r[k] for k in ("sched", "rho", "seed", "near_future", "online", "writes", "B")} for r in rs])
    df = df.drop_duplicates(["sched", "rho", "seed"])
    out = []
    for rho in sorted(df.rho.unique()):
        for met in ("near_future", "online"):
            piv = df[df.rho == rho].pivot(index="seed", columns="sched", values=met) * 100
            rows = []
            for a, b in COMP:
                d = (piv[a] - piv[b]).dropna()
                t = stats.ttest_rel(piv.loc[d.index, a], piv.loc[d.index, b])
                rows.append(dict(rho=rho, metric=met, a=a, b=b, n=len(d), mean=d.mean(), sd=d.std(ddof=1),
                                 lo=d.mean() - stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)),
                                 hi=d.mean() + stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)),
                                 p=t.pvalue, base=piv[b].mean()))
            adj = holm([r["p"] for r in rows])
            for r, q in zip(rows, adj):
                r["p_holm"] = q; r["sig"] = q < 0.05
            out += rows
    st = pd.DataFrame(out); st.to_csv("icml/stats_news.csv", index=False)
    pd.set_option("display.width", 200)
    print(st[["rho", "metric", "a", "b", "mean", "lo", "hi", "p_holm", "sig", "base"]].round(3).to_string())
    spend = df.assign(s=df.writes / df.B).groupby(["rho", "sched"]).s.mean()
    print(spend.round(3).to_string())
    # macros
    L = []
    for _, r in st.iterrows():
        pct = "Two" if abs(r.rho - 0.02) < 1e-9 else "Five"
        met = "Nf" if r.metric == "near_future" else "Onl"
        nm = TAG[r.a] + ("VsBoost" if r.b == "lrboost" else "")
        base = f"News{met}{pct}{nm}"
        L.append(f"\\newcommand{{\\{base}}}{{{r['mean']:+.2f}}}")
        L.append(f"\\newcommand{{\\{base}Ci}}{{[{r.lo:+.2f}, {r.hi:+.2f}]}}")
        L.append(f"\\newcommand{{\\{base}P}}{{{r.p_holm:.3g}}}")
    for rho in sorted(df.rho.unique()):
        pct = "Two" if abs(rho - 0.02) < 1e-9 else "Five"
        for met, mt in (("near_future", "Nf"), ("online", "Onl")):
            L.append(f"\\newcommand{{\\News{mt}{pct}Uni}}{{{df[(df.rho == rho) & (df.sched == 'uniform')][met].mean() * 100:.1f}}}")
    L.append(f"\\newcommand{{\\NewsSeeds}}{{{df.seed.nunique()}}}")
    open("icml/paper/results_news.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
