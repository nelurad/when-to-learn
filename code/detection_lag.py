"""Detection positions of the Proposition-3 controller against the exact task boundaries; writes paper/results_lag.tex.
Run from results/ (needs torch for the cached labels)."""
import sys, json, numpy as np
sys.path.insert(0, 'icml'); import when_cifar as WC
rs = [json.loads(l) for l in open('icml/test_runs_theory_cifar.jsonl')]
L = []
for name, tag in (('cifar10', 'Ten'), ('cifar100', 'Hund')):
    ytr = WC.get_data(name, 'feat')[1].numpy(); tasks = WC.tasks_for(name)
    sw = list(np.cumsum([int(np.isin(ytr, cl).sum()) for cl in tasks])[:-1])
    lags, far, n = [], 0, 0
    for r in rs:
        if r['name'] != name or r['gradual']: continue
        for b in r['bursts']:
            n += 1; d = [b[0] - s for s in sw if 0 <= b[0] - s]
            if not d or min(d) > 300: far += 1
            else: lags.append(min(d))
    assert far == 0
    L += [f"\\newcommand{{\\ThLag{tag}Med}}{{{np.median(lags):.0f}}}", f"\\newcommand{{\\ThLag{tag}Max}}{{{max(lags)}}}",
          f"\\newcommand{{\\ThDet{tag}}}{{{n}}}", f"\\newcommand{{\\ThDetPer{tag}}}{{{len(sw)}}}"]
open('icml/paper/results_lag.tex', 'w').write("\n".join(L) + "\n")
