"""Drift diagnostics and per-month figure for the HuffPost runs; appends macros to paper/results_news.tex.
Run from results/ after analyze_news.py."""
import json, sys, os
import numpy as np
sys.path.insert(0, "icml")
import when_news as N


def js(p, q):
    m = (p + q) / 2
    return 0.5 * (p * np.log(p / m)).sum() + 0.5 * (q * np.log(q / m)).sum()


def diagnostics():
    meta, _ = N.load()
    stream, _ = N.split(meta, list(range(2014, 2018)))
    ym = meta.ym.values[stream]; y = meta.y.values[stream]; C = meta.y.max() + 1
    months = sorted(set(ym))
    H = np.stack([np.bincount(y[ym == m], minlength=C) + 0.5 for m in months]); H /= H.sum(1, keepdims=True)
    adj = np.array([js(H[i], H[i - 1]) for i in range(1, len(months))])
    far12 = np.array([js(H[i], H[i - 12]) for i in range(12, len(months))])
    rng = np.random.RandomState(0); nf = []
    for m in months:
        yy = y[ym == m].copy(); rng.shuffle(yy); h = len(yy) // 2
        a = np.bincount(yy[:h], minlength=C) + .5; b = np.bincount(yy[h:], minlength=C) + .5
        nf.append(js(a / a.sum(), b / b.sum()))
    return months, adj, np.median(adj), np.median(far12), np.median(nf)


def by_month(rs, rho, months):
    g = lambda s: sorted([r for r in rs if r["rho"] == rho and r["sched"] == s and "error" not in r], key=lambda r: r["seed"])
    u, o = g("uniform"), g("oracle")
    ms = months[1:]
    assert len(ms) == len(u[0]["nf_curve"])
    A = lambda runs: np.array([[a for _, a in r["nf_curve"]] for r in runs]) * 100
    d = A(o) - A(u)
    cm = set(u[0]["change_months"])
    isc = np.array([m in cm for m in ms]); nxt = np.r_[False, isc[:-1]] & ~isc
    first6 = np.arange(len(ms)) < 6
    rest = ~isc & ~nxt & ~first6
    return ms, d, isc, nxt, rest, sorted(cm)


def main():
    months, adj, jsadj, js12, jsnoise = diagnostics()
    rs = [json.loads(l) for l in open("icml/test_runs_news.jsonl") if l.strip()]
    L = [f"\\newcommand{{\\NewsJsAdj}}{{{jsadj:.4f}}}", f"\\newcommand{{\\NewsJsYear}}{{{js12:.3f}}}",
         f"\\newcommand{{\\NewsJsNoise}}{{{jsnoise:.4f}}}", f"\\newcommand{{\\NewsJsAbrupt}}{{{np.log(2):.2f}}}"]
    out = {}
    for rho, pct in ((0.02, "Two"), (0.05, "Five")):
        ms, d, isc, nxt, rest, cm = by_month(rs, rho, months)
        out[rho] = (ms, d, isc, cm)
        for nm, mask in (("Shift", isc), ("After", nxt), ("Rest", rest)):
            per_seed = d[:, mask].mean(1)
            se = per_seed.std(ddof=1) / np.sqrt(len(per_seed))
            L.append(f"\\newcommand{{\\NewsOrc{nm}{pct}}}{{{per_seed.mean():+.2f}}}")
            print(rho, nm, f"{per_seed.mean():+.2f} +- {se:.2f} (months={mask.sum()})")
    L.append("\\newcommand{\\NewsShiftMonths}{" + ", ".join(cm) + "}")
    with open("icml/paper/results_news.tex", "a") as f:
        f.write("\n".join(L) + "\n")
    print(f"JS adj {jsadj:.4f} year {js12:.3f} noise {jsnoise:.4f}")
    return months, adj, jsnoise, out


if __name__ == "__main__":
    main()
