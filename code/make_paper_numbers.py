"""Writes every results number the paper uses, from the saved test runs:
paper/results_macros.tex (inline numbers), paper/tab_main.tex (Table 1) and
paper/tab_full.tex (appendix tables). Run from the work folder: python icml/make_paper_numbers.py"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A

P = "icml/paper"
SCH = ["random", "oracle", "lrboost", "ctrl", "bayes", "rccda"]
NAME = {"random": "Random times", "oracle": "Oracle burst", "lrboost": "Learning-rate boost",
        "ctrl": "Load controller", "bayes": "Bayesian trigger", "rccda": "RCCDA",
        "oracle_vs_lrboost": "Burst $-$ boost"}
SETS = [("cifar10", "feat"), ("cifar100", "feat"), ("cifar10", "cnn")]
SETNAME = {("cifar10", "feat"): "CIFAR-10", ("cifar100", "feat"): "CIFAR-100", ("cifar10", "cnn"): "CIFAR-10, CNN"}


def fmt(d, p, se=None):
    s = f"{d:+.1f}".replace("-", "$-$")
    if se is not None:
        s += f"\\,{{\\scriptsize$\\pm${se:.2f}}}" if se < 0.1 else f"\\,{{\\scriptsize$\\pm${se:.1f}}}"
    return s + ("$^{*}$" if p < 0.05 else "")


def load_all():
    paths = [f"icml/test_runs_{n}_{l}_v2.jsonl" for n, l in SETS if os.path.exists(f"icml/test_runs_{n}_{l}_v2.jsonl")]
    d = A.load(paths)
    o = A.paired(d)
    o.to_csv("icml/stats_all_v2.csv", index=False)
    return d, o


def sel(o, name, learner, metric, gradual=False, noise=0.0, content="er", rho=0.05):
    return o[(o.name == name) & (o.learner == learner) & (o.metric == metric) & (o.gradual == gradual)
             & (np.isclose(o.noise, noise)) & (o.content == content) & (np.isclose(o.rho, rho))].set_index("sched")


def main_table(o):
    cols = [(n, l, g) for n, l in SETS for g in (False, True)]
    have = [(n, l, g) for n, l, g in cols if len(sel(o, n, l, "online", g))]
    lines = ["\\begin{tabular}{l" + "r" * len(have) + "}", "\\toprule"]
    head = " & ".join(f"\\multicolumn{{1}}{{c}}{{{SETNAME[(n, l)]}, {'gradual' if g else 'abrupt'}}}" for n, l, g in have)
    for metric, mname in (("online", "Online accuracy"), ("anytime", "Anytime test accuracy")):
        lines += [f"\\multicolumn{{{len(have) + 1}}}{{l}}{{\\textit{{{mname}, difference from evenly spaced (points)}}}}\\\\"]
        if metric == "online":
            lines += [" & " + " & ".join(f"{SETNAME[(n, l)]}" for n, l, g in have) + "\\\\",
                      " & " + " & ".join("gradual" if g else "abrupt" for n, l, g in have) + "\\\\", "\\midrule"]
        base = []
        for n, l, g in have:
            s = sel(o, n, l, metric, g)
            base.append(f"{s['base'].iloc[0]:.1f}")
        lines.append("Evenly spaced (level) & " + " & ".join(base) + "\\\\")
        for sch in SCH + ["oracle_vs_lrboost"]:
            row = []
            for n, l, g in have:
                s = sel(o, n, l, metric, g)
                row.append(fmt(s.loc[sch, "diff"], s.loc[sch, "p_holm"], s.loc[sch, "se"]) if sch in s.index else "")
            lines.append(NAME[sch] + " & " + " & ".join(row) + "\\\\")
        lines.append("\\midrule" if metric == "online" else "\\bottomrule")
    lines.append("\\end{tabular}")
    open(f"{P}/tab_main.tex", "w").write("\n".join(lines) + "\n")


def full_tables(o):
    out = []
    for n, l in SETS:
        for metric, mname in (("online", "online accuracy"), ("online_post", "online accuracy over the first 20\\% of each task"),
                              ("anytime", "anytime test accuracy"), ("final", "final test accuracy")):
            v = o[(o.name == n) & (o.learner == l) & (o.metric == metric)]
            if v.empty:
                continue
            conds = v[["gradual", "noise", "content", "rho"]].drop_duplicates().sort_values(["gradual", "noise", "content", "rho"])
            out += ["\\begin{table}[h]", "\\centering\\small",
                    f"\\caption{{{SETNAME[(n, l)]}: {mname}. Paired difference from evenly spaced updates (points), mean $\\pm$ s.e.\\ over test seeds; $^{{*}}$ Holm-corrected $p<.05$. Level = evenly spaced (\\%).}}",
                    "\\begin{tabular}{llr r" + "r" * 7 + "}", "\\toprule",
                    "Stream & Content & Budget & Level & " + " & ".join(["Random", "Oracle", "LR boost", "Load", "Bayes", "RCCDA", "Burst$-$boost"]) + "\\\\", "\\midrule"]
            for _, c in conds.iterrows():
                s = v[(v.gradual == c.gradual) & np.isclose(v.noise, c.noise) & (v.content == c.content) & np.isclose(v.rho, c.rho)].set_index("sched")
                stream = ("gradual" if c.gradual else "abrupt") + (f", {int(c.noise*100)}\\% noise" if c.noise > 0 else "")
                cells = [fmt(s.loc[k, "diff"], s.loc[k, "p_holm"]) if k in s.index else "" for k in SCH + ["oracle_vs_lrboost"]]
                out.append(f"{stream} & {'DER++' if c.content == 'derpp' else 'ER'} & {int(round(c.rho*100))}\\% & {s['base'].iloc[0]:.1f} & " + " & ".join(cells) + "\\\\")
            out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    open(f"{P}/tab_full.tex", "w").write("\n".join(out))


def macros(o, d):
    M = {}
    def rng(v):
        return v["diff"].min(), v["diff"].max()
    for n, l in SETS:
        tag = {"cifar10feat": "Ten", "cifar100feat": "Hund", "cifar10cnn": "Cnn"}[n + l]
        v = o[(o.name == n) & (o.learner == l)]
        if v.empty:
            continue
        ab = v[(~v.gradual) & (v.noise == 0)]; gr = v[(v.gradual) & (v.noise == 0)]
        for met, mt in (("online", "Onl"), ("online_post", "Post"), ("anytime", "Any"), ("final", "Fin"),
                        ("new_acc", "New"), ("old_acc", "Old"), ("forgetting", "Forg")):
            for part, x in (("Abr", ab), ("Grad", gr)):
                for sch, st in (("oracle", "Orc"), ("oracle_vs_lrboost", "Boost"), ("ctrl", "Ctrl"), ("bayes", "Bayes"), ("rccda", "Rccda")):
                    y = x[(x.metric == met) & (x.sched == sch)]
                    if y.empty:
                        continue
                    lo, hi = rng(y)
                    M[f"{tag}{mt}{part}{st}Lo"] = f"{lo:.1f}"; M[f"{tag}{mt}{part}{st}Hi"] = f"{hi:.1f}"
                    M[f"{tag}{mt}{part}{st}Sig"] = f"{int((y.p_holm < .05).sum())}"
                    M[f"{tag}{mt}{part}{st}Pos"] = f"{int(((y.p_holm < .05) & (y['diff'] > 0)).sum())}"
                    M[f"{tag}{mt}{part}{st}Neg"] = f"{int(((y.p_holm < .05) & (y['diff'] < 0)).sum())}"
                    M[f"{tag}{mt}{part}{st}N"] = f"{len(y)}"
        M[f"{tag}Seeds"] = f"{int(d[(d.name == n) & (d.learner == l)].seed.nunique())}"
        nz = v[(v.noise > 0) & (v.metric == "online")]
        for sch, st in (("oracle", "Orc"), ("ctrl", "Ctrl"), ("bayes", "Bayes"), ("rccda", "Rccda"), ("lrboost", "Lrb")):
            y = nz[nz.sched == sch]
            if len(y):
                M[f"{tag}OnlNoise{st}"] = f"{y['diff'].iloc[0]:.1f}"
    lines = ["% Written by icml/make_paper_numbers.py from the saved test runs. Do not edit by hand."]
    for k, val in sorted(M.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{val}}}")
    open(f"{P}/results_macros.tex", "w").write("\n".join(lines) + "\n")
    return M


def tuning_table():
    rows = []
    for f, lab in (("icml/tuned_cifar10.json", "CIFAR-10"), ("icml/tuned_cifar100.json", "CIFAR-100"),
                   ("icml/tuned_cifar10_cnn.json", "CIFAR-10, CNN")):
        if not os.path.exists(f):
            continue
        for k, t in json.load(open(f)).items():
            _, c, r = k.split("|")
            g = lambda s, key: (t.get(s) or {}).get(key, "")
            rows.append(f"{lab} & {'DER++' if c == 'derpp' else 'ER'} & {int(round(float(r)*100))}\\% & {t['lr']:g} & "
                        f"{g('ctrl','thr'):g} / {int(g('ctrl','bank_steps'))} & {g('bayes','kappa'):g} / {g('bayes','pthr'):g} & "
                        f"{g('rccda','V'):g} / {g('rccda','Kd'):g} & {g('lrboost','boost'):g}\\\\")
    out = ["\\begin{tabular}{llrrcccc}", "\\toprule",
           "Data & Content & Budget & LR & Load: $\\theta$ / bank steps & Bayes: $\\kappa$ / threshold & RCCDA: $V$ / $K_d$ & Boost\\\\",
           "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]
    open(f"{P}/tab_tuning.tex", "w").write("\n".join(out) + "\n")


def load_v3():
    """Per-task (adaptation vs retention) reruns: ER, abrupt and gradual, all budgets."""
    A.METRICS.update({"new_acc": "new_acc", "old_acc": "old_acc", "forgetting": "forgetting"})
    d = A.load([f"icml/test_runs_{n}_feat_v3.jsonl" for n in ("cifar10", "cifar100")])
    o = A.paired(d)
    o.to_csv("icml/stats_v3.csv", index=False)
    return d, o


if __name__ == "__main__":
    d, o = load_all()
    main_table(o); full_tables(o); tuning_table()
    d3, o3 = load_v3()
    o_all = pd.concat([o, o3[o3.metric.isin(["new_acc", "old_acc", "forgetting"])]])
    M = macros(o_all, d)
    print(len(M), "macros")
