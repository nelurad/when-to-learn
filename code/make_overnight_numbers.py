"""Macros and tables for the Proposition-3 controller and the oracle-split sweep, from stats_overnight.csv
and the saved runs. Run from results/: python3 icml/make_overnight_numbers.py"""
import json
import numpy as np, pandas as pd

st = pd.read_csv("icml/stats_overnight.csv")
B = st[st.part == "B"]; A = st[st.part == "A"]
L = []
TAG = {"cifar10": "Ten", "cifar100": "Hund", "news": "News"}
RH = {0.02: "Two", 0.05: "Five", 0.10: "Ten"}


def fmt(x):
    return f"{x:+.2f}".replace("+", "+").replace("-", "$-$")


def row(name, metric, vs, rho, grad):
    r = B[(B.name == name) & (B.metric == metric) & (B.vs == vs) & (abs(B.rho - rho) < 1e-9) & (B.gradual == grad)]
    return r.iloc[0] if len(r) else None


# table: online accuracy (CIFAR) and near-future accuracy (news), vs even spacing and vs oracle
lines = []
for name in ("cifar10", "cifar100"):
    for grad in (False, True):
        cells = []
        for vs in ("uniform", "oracle"):
            for rho in (0.02, 0.05, 0.10):
                r = row(name, "online", vs, rho, grad)
                cells.append(f"{r['mean']:.1f}" + ("$^{*}$" if r.sig else ""))
        nm = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}[name]
        lines.append(f"{nm}, {'gradual' if grad else 'abrupt'} & " + " & ".join(cells).replace("-", "$-$") + r" \\")
cells = []
for vs in ("uniform", "oracle"):
    for rho in (0.02, 0.05, None):
        if rho is None:
            cells.append("--"); continue
        r = row("news", "near_future", vs, rho, False)
        cells.append(f"{r['mean']:.1f}" + ("$^{*}$" if r.sig else ""))
lines.append("News (near-future) & " + " & ".join(cells).replace("-", "$-$").replace("$-$$-$", "--") + r" \\")
tab = (r"\begin{tabular}{lcccccc}" "\n" r"\toprule" "\n"
       r" & \multicolumn{3}{c}{vs.\ even spacing} & \multicolumn{3}{c}{vs.\ oracle} \\" "\n"
       r"Stream & 2\% & 5\% & 10\% & 2\% & 5\% & 10\% \\" "\n" r"\midrule" "\n" + "\n".join(lines) + "\n"
       r"\bottomrule" "\n" r"\end{tabular}" "\n")
open("icml/paper/tab_theory.tex", "w").write(tab)

# key macros
for name in ("cifar10", "cifar100"):
    ab = B[(B.name == name) & (B.metric == "online") & (B.vs == "uniform") & (~B.gradual)]
    sig = ab[ab.sig & (ab["mean"] > 0)]
    L.append(f"\\newcommand{{\\Th{TAG[name]}OnlAbrLo}}{{{sig['mean'].min():.1f}}}")
    L.append(f"\\newcommand{{\\Th{TAG[name]}OnlAbrHi}}{{{sig['mean'].max():.1f}}}")
    gr = B[(B.name == name) & (B.metric == "online") & (B.vs == "uniform") & (B.gradual)]
    L.append(f"\\newcommand{{\\Th{TAG[name]}OnlGradLo}}{{{gr['mean'].min():.1f}}}")
    L.append(f"\\newcommand{{\\Th{TAG[name]}OnlGradHi}}{{{gr['mean'].max():.1f}}}")
    for rho in (0.02, 0.05, 0.10):
        for vs, nm in (("uniform", "Uni"), ("oracle", "Orc"), ("ctrl", "Ctrl")):
            for grad, g in ((False, "Abr"), (True, "Grad")):
                r = row(name, "online", vs, rho, grad)
                L.append(f"\\newcommand{{\\Th{TAG[name]}Onl{g}{RH[rho]}{nm}}}{{{r['mean']:.1f}}}")
        r = row(name, "new_acc", "uniform", rho, False); L.append(f"\\newcommand{{\\Th{TAG[name]}NewAbr{RH[rho]}}}{{{r['mean']:.1f}}}")
        r = row(name, "old_acc", "uniform", rho, False); L.append(f"\\newcommand{{\\Th{TAG[name]}OldAbr{RH[rho]}}}{{{r['mean']:.1f}}}")
for rho in (0.02, 0.05):
    for vs, nm in (("uniform", "Uni"), ("oracle", "Orc"), ("ctrl", "Ctrl")):
        r = row("news", "near_future", vs, rho, False)
        L.append(f"\\newcommand{{\\ThNewsNf{RH[rho]}{nm}}}{{{r['mean']:.1f}}}")
        L.append(f"\\newcommand{{\\ThNewsNf{RH[rho]}{nm}P}}{{{r.p_holm:.2g}}}")

gr = B[(B.metric == "online") & (B.vs == "uniform") & (B.gradual) & (B.name != "news")]
assert gr.sig.all() and (gr["mean"] < 0).all()
L.append(f"\\newcommand{{\\ThGradLossLo}}{{{-gr['mean'].max():.1f}}}")
L.append(f"\\newcommand{{\\ThGradLossHi}}{{{-gr['mean'].min():.1f}}}")
go = B[(B.metric == "online") & (B.vs == "oracle") & (B.gradual) & (B.name != "news")]
L.append(f"\\newcommand{{\\ThGradBeatOrc}}{{{int(((go['mean'] > 0) & go.sig).sum())}}}")
L.append(f"\\newcommand{{\\ThGradN}}{{{len(go)}}}")
# share of the oracle's online gain the controller recovers (abrupt, where both are positive)
ratios = []
for name in ("cifar10", "cifar100"):
    for rho in (0.02, 0.05, 0.10):
        th = row(name, "online", "uniform", rho, False)["mean"]; d = row(name, "online", "oracle", rho, False)["mean"]
        orc = th - d
        if th > 0 and orc > 0:
            ratios.append(th / orc)
L.append(f"\\newcommand{{\\ThRecoverLo}}{{{100 * min(ratios):.0f}}}")
L.append(f"\\newcommand{{\\ThRecoverHi}}{{{100 * max(ratios):.0f}}}")

# detection and burst statistics from the runs
for f, key in (("icml/test_runs_theory_cifar.jsonl", None), ("icml/test_runs_theory_news.jsonl", None)):
    pass
rs = [json.loads(l) for l in open("icml/test_runs_theory_cifar.jsonl")]
ab = [r for r in rs if not r["gradual"]]
nb10 = sorted(set(len(r["bursts"]) for r in ab if r["name"] == "cifar10"))
nb100 = sorted(set(len(r["bursts"]) for r in ab if r["name"] == "cifar100"))
assert nb10 == [4] and nb100 == [9], (nb10, nb100)
sizes = [np.mean([b[2] for b in r["bursts"]]) for r in ab if r["bursts"] and np.mean([b[2] for b in r["bursts"]]) > 0]
L.append(f"\\newcommand{{\\ThBurstLo}}{{{min(sizes):.0f}}}")
L.append(f"\\newcommand{{\\ThBurstHi}}{{{max(sizes):.0f}}}")
gr = [r for r in rs if r["gradual"]]
L.append(f"\\newcommand{{\\ThGradBursts}}{{{np.mean([sum(1 for b in r['bursts'] if b[2] > 0) for r in gr]):.2f}}}")
ns = [json.loads(l) for l in open("icml/test_runs_theory_news.jsonl")]
L.append(f"\\newcommand{{\\ThNewsBursts}}{{{np.mean([sum(1 for b in r['bursts'] if b[2] > 0) for r in ns]):.1f}}}")
L.append(f"\\newcommand{{\\ThNewsShare}}{{{np.mean([r['final_share'] for r in ns]):.2f}}}")

# oracle split sweep: ranges of online gain vs even spacing and of burst-minus-boost on current classes
for name in ("cifar10", "cifar100"):
    a = A[(A.name == name) & (A.metric == "online")]
    L.append(f"\\newcommand{{\\Split{TAG[name]}OnlLo}}{{{a['mean'].min():.1f}}}")
    L.append(f"\\newcommand{{\\Split{TAG[name]}OnlHi}}{{{a['mean'].max():.1f}}}")
    a = A[(A.name == name) & (A.metric == "new_acc")]
    L.append(f"\\newcommand{{\\Split{TAG[name]}NewLo}}{{{a['mean'].min():.1f}}}")
    L.append(f"\\newcommand{{\\Split{TAG[name]}NewHi}}{{{a['mean'].max():.1f}}}")
    L.append(f"\\newcommand{{\\Split{TAG[name]}AllSig}}{{{'all' if A[(A.name == name) & (A.metric.isin(['online', 'new_acc']))].sig.all() else 'not all'}}}")
open("icml/paper/results_overnight.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L)); print(tab)
