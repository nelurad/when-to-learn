"""When to learn on natural drift: HuffPost news headlines in date order (Misra 2022; Hugging Face
heegyu/news-category-dataset). Same learner, content rule (ER) and schedules as when_cifar.py.

Design, fixed before any test run:
  * Features: frozen sentence embeddings (all-MiniLM-L6-v2, mean pooling) of "headline. description".
  * Streams: articles in date order (ties shuffled by the seed). Tuning stream = 2012-2013;
    test stream = 2014-2017. 10% of each calendar month is held out (fixed permutation) as test items.
  * Primary measure: near-future accuracy = at the start of each month, accuracy of the current
    model on the held-out items of that month (data the learner has not yet seen; Hammoud et al. 2023).
    Secondary: online accuracy on the stream.
  * Hindsight oracle: the 8 months whose label distribution differs most (Jensen-Shannon) from the
    month before, computed from the stream itself; it spends half its budget evenly and half in bursts
    over W steps after the start of each such month, W = 5% of the mean gap between them. The
    learning-rate boost uses the same windows. No schedule but the oracle and boost sees these months.
"""
import os, math, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
CACHE = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "news")
_D = {}
DEFAULTS = dict(recent=20, nrec=10, nrep=10, buffer=200, beta_bank=0.5, bank_steps=4000, thr=0.5,
                fast=0.9, slow=0.995, boost=4.0, W_frac=0.05, kappa=3.0, pthr=0.5, V=1.0, Kp=1.0, Kd=0.0,
                n_change=8, kq=1.0, Pp=4000, gamma_hat=0.05)


def load():
    if "d" in _D:
        return _D["d"]
    meta = pd.read_parquet(f"{CACHE}/meta.parquet")
    X = np.load(f"{CACHE}/emb_minilm.npy").astype(np.float32)
    mu, sd = X[meta.year <= 2013].mean(0), X[meta.year <= 2013].std(0) + 1e-6
    X = (X - mu) / sd
    _D["d"] = (meta, torch.from_numpy(X))
    return _D["d"]


def split(meta, years):
    """Stream rows and held-out rows for a range of years: 10% of each month held out (seed 0)."""
    rows = meta[meta.year.isin(years)]
    rng = np.random.RandomState(0)
    held = np.zeros(len(meta), bool)
    for _, g in rows.groupby("ym"):
        idx = g.index.values
        held[rng.choice(idx, max(1, len(idx) // 10), replace=False)] = True
    stream = rows.index.values[~held[rows.index.values]]
    test = rows.index.values[held[rows.index.values]]
    return stream, test


def change_months(meta, stream, k):
    ym = meta.ym.values[stream]; y = meta.y.values[stream]; C = meta.y.max() + 1
    months = sorted(set(ym))
    H = np.stack([np.bincount(y[ym == m], minlength=C) + 0.5 for m in months]); H /= H.sum(1, keepdims=True)
    def js(p, q):
        mm = (p + q) / 2
        return 0.5 * (p * np.log(p / mm)).sum() + 0.5 * (q * np.log(q / mm)).sum()
    score = [js(H[i], H[i - 1]) for i in range(1, len(months))]
    top = sorted(np.argsort(score)[::-1][:k] + 1)
    return [months[i] for i in top]


class Head(nn.Module):
    def __init__(self, d, C):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, C))
    def forward(self, x): return self.net(x)


def run(cfg):
    c = dict(DEFAULTS); c.update(cfg)
    sched, rho, lr, seed = c["sched"], c["rho"], c["lr"], c["seed"]
    meta, X = load()
    years = list(range(2012, 2014)) if c["split"] == "val" else list(range(2014, 2018))
    stream, test = split(meta, years)
    rng = np.random.RandomState(seed); torch.manual_seed(seed)
    # date order, ties shuffled by the seed
    key = meta.date.values[stream].astype("datetime64[D]").astype(np.int64) + rng.rand(len(stream))
    order = stream[np.argsort(key, kind="stable")]; T = len(order)
    yall = torch.from_numpy(meta.y.values.astype(np.int64)); C = int(meta.y.max()) + 1
    ym = meta.ym.values
    # month boundaries in the stream; evaluation at the first step of each month on its held-out items
    starts = [0] + [t for t in range(1, T) if ym[order[t]] != ym[order[t - 1]]]
    test_by_month = {m: test[ym[test] == m] for m in set(ym[test])}
    cm = change_months(meta, stream, c["n_change"])
    bounds = [0] + [s for s in starts if ym[order[s]] in cm]
    gap = T / max(1, len(bounds) - 1); W = max(1, int(c["W_frac"] * gap))
    model = Head(X.shape[1], C); opt = torch.optim.SGD(model.parameters(), lr=lr)
    B = int(round(rho * T))
    in_window = np.zeros(T, bool)
    for b0 in bounds[1:]:
        in_window[b0:b0 + W] = True
    fixed = None
    if sched in ("uniform", "lrboost"):
        fixed = np.zeros(T, int); fixed[np.round(np.linspace(0, T - 1, B)).astype(int)] += 1
    elif sched == "random":
        fixed = np.zeros(T, int); fixed[np.sort(rng.choice(T, B, replace=False))] += 1
    elif sched == "oracle":
        fixed = np.zeros(T, int); half = B // 2
        fixed[np.round(np.linspace(0, T - 1, B - half)).astype(int)] += 1
        sw = bounds[1:]; per = half // len(sw); extra = half - per * len(sw)
        for k, b0 in enumerate(sw):
            ts = b0 + np.arange(min(W, T - b0)); n = per + (1 if k < extra else 0)
            np.add.at(fixed, ts[np.round(np.linspace(0, len(ts) - 1, n)).astype(int)], 1)
    need_loss = sched in ("ctrl", "bayes", "rccda", "theory")
    tc_ctrl = None
    if sched == "theory":
        from theory_ctrl import TheoryController
        tc_ctrl = TheoryController(rho, c["thr"], c["kq"], c["Pp"], gamma=c["gamma_hat"], fast=c.get("tfast", 0.98), slow=c.get("tslow", 0.998), T=T)
    buf, seen, recent, spent = [], 0, [], 0
    m = v = None; floor_acc = 0.0; cap = c["beta_bank"] * rho * c["bank_steps"]; bank = cap
    pc = 0.0; hazard = 1.0 / gap; Q = 0.0; lmin = lprev = None; lwin = []
    correct = np.zeros(T, np.int8); nf = []
    start_set = set(starts)
    for t in range(T):
        i = int(order[t])
        if t in start_set and t > 0:
            ids = test_by_month.get(ym[i])
            if ids is not None and len(ids):
                with torch.no_grad():
                    nf.append((t, float((model(X[ids]).argmax(1) == yall[ids]).float().mean())))
        recent.append(t); recent = recent[-c["recent"]:]; seen += 1
        if len(buf) < c["buffer"]:
            buf.append(t)
        else:
            j = rng.randint(seen)
            if j < c["buffer"]:
                buf[j] = t
        with torch.no_grad():
            logit = model(X[i:i + 1])
        correct[t] = int(logit.argmax(1).item() == int(yall[i]))
        if need_loss:
            l = F.cross_entropy(logit, yall[i:i + 1]).item()
        n_up = 0
        if fixed is not None:
            n_up = int(fixed[t])
        elif sched in ("ctrl", "bayes"):
            floor_acc += (1 - c["beta_bank"]) * rho; n_up = int(floor_acc); floor_acc -= n_up
            bank = min(bank + c["beta_bank"] * rho, cap)
            if sched == "ctrl":
                if m is None: m, v = l, l
                m = c["fast"] * m + (1 - c["fast"]) * l; v = c["slow"] * v + (1 - c["slow"]) * l
                trig = m / (v + 1e-8) > 1 + c["thr"]
            else:
                if v is None: v = l
                prior = pc * (1 - 0.02) + (1 - pc) * hazard
                l0 = math.exp(-l / v) / v; l1 = math.exp(-l / (c["kappa"] * v)) / (c["kappa"] * v)
                pc = prior * l1 / (prior * l1 + (1 - prior) * l0 + 1e-300)
                v = c["slow"] * v + (1 - c["slow"]) * l
                trig = pc > c["pthr"]
            k = 1 if (trig and bank >= 1) else 0
            if k == 0 and bank >= cap - 1e-9 and cap >= 1:
                k = 1
            bank -= k; n_up += k
        elif sched == "theory":
            n_up = tc_ctrl.step(l, t)
        elif sched == "rccda":
            lwin.append(l); lwin = lwin[-20:]; lb = float(np.mean(lwin))
            lmin = lb if lmin is None else min(lmin, lb)
            G = c["Kp"] * (lb - lmin) + c["Kd"] * ((lb - lprev) if lprev is not None else 0.0); lprev = lb
            n_up = 1 if c["V"] * G > Q + 0.5 * (1 - 2 * rho) else 0
            Q = max(0.0, Q + n_up - rho)
        n_up = int(min(n_up, B - spent))
        if sched == "lrboost":
            f = c["boost"] if in_window[t] else 1.0
            for gp in opt.param_groups: gp["lr"] = lr * f
        for _ in range(n_up):
            idx = [recent[k] for k in rng.randint(len(recent), size=c["nrec"])] + [buf[k] for k in rng.randint(len(buf), size=c["nrep"])]
            opt.zero_grad(); loss = F.cross_entropy(model(X[order[idx]]), yall[order[idx]]); loss.backward(); opt.step()
            spent += 1
    nfa = np.array([a for _, a in nf])
    return dict(name="news", sched=sched, rho=rho, lr=lr, seed=seed, split=c["split"], T=T, B=B, writes=int(spent),
                near_future=float(nfa.mean()), online=float(correct.mean()),
                online_curve=[float(correct[a:b].mean()) for a, b in zip(np.linspace(0, T, 101).astype(int)[:-1], np.linspace(0, T, 101).astype(int)[1:])],
                nf_curve=[[int(t), round(a, 4)] for t, a in nf], change_months=[str(x) for x in cm], W=W,
                **{k: c[k] for k in ("boost", "thr", "bank_steps", "kappa", "pthr", "V", "Kd", "kq", "Pp", "gamma_hat")},
                **({"bursts": tc_ctrl.bursts, "final_share": tc_ctrl.s} if tc_ctrl is not None else {}))
