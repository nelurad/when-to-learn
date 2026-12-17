"""Rerun of the feature-learner test grid with per-task accuracy recorded (adaptation vs retention).
ER content, budgets 2/5/10%, abrupt and gradual streams, all 7 schedules, test seeds 0-9, settings
from icml/tuned_<dataset>.json (unchanged). Appends to icml/test_runs_<dataset>_feat_v3.jsonl."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid as G


def main(name, procs=2):
    keep = [c for c in G.cfgs(name, "feat") if c["content"] == "er" and c["noise"] == 0]
    path = f"icml/test_runs_{name}_feat_v3.jsonl"
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                done.add(G.key(r))
    todo = [c for c in keep if G.key(c) not in done]
    print(name, "runs to do:", len(todo), flush=True)
    from multiprocessing import Pool
    with Pool(procs) as pool, open(path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(G.one, todo)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 50 == 0:
                print(i, flush=True)
