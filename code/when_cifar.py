"""When to learn: CIFAR-scale experiments.

One sample arrives per step. Every schedule uses the same learner, optimizer and content rule;
schedules differ only in WHEN updates happen (and, for the learning-rate boost, in step size).

Learners
  feat : frozen ImageNet-pretrained ResNet-18 features (512-d) -> trainable MLP head 512-256-C
  cnn  : small CNN trained from scratch on raw 32x32 images (Split CIFAR-10 only)
Content rules (what one update contains)
  er    : SGD step on 10 of the 20 most recent samples + 10 from a reservoir replay buffer
  derpp : er + DER++ terms on replayed samples (alpha * MSE to stored logits + beta * CE)
Schedules (when updates happen; every schedule is capped at B = rho * T updates)
  uniform, random     : evenly spaced / random times
  oracle              : knows task switches; half the budget evenly, half in a burst over the
                        W steps after each switch (W = 5% of a task)
  lrboost             : uniform times, step size multiplied by `boost` in the same windows
  ctrl                : load controller (floor + bank), trigger = fast/slow loss ratio
  bayes               : same floor + bank, trigger = posterior that a change has just happened
  rccda               : drift-plus-penalty rule of Piaseczny et al. (2025), our reimplementation
"""
import os, math, json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
CACHE = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "cifar")
_DATA = {}


def get_data(name, learner):
    """Returns (train_x, train_y, val_x, val_y, test_x, test_y) as torch tensors.
    Validation = the last 10% of the training split (fixed permutation, seed 0)."""
    key = (name, learner)
    if key in _DATA:
        return _DATA[key]
    ytr = np.load(f"{CACHE}/{name}_train_y.npy"); yte = np.load(f"{CACHE}/{name}_test_y.npy")
    if learner == "feat":
        Xtr = np.load(f"{CACHE}/{name}_train_feat_r18.npy").astype(np.float32)
        Xte = np.load(f"{CACHE}/{name}_test_feat_r18.npy").astype(np.float32)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    else:
        Xtr = np.load(f"{CACHE}/{name}_train_x_uint8.npy"); Xte = np.load(f"{CACHE}/{name}_test_x_uint8.npy")
        Xtr = Xtr.transpose(0, 3, 1, 2).astype(np.float32) / 255.; Xte = Xte.transpose(0, 3, 1, 2).astype(np.float32) / 255.
        mu = Xtr.mean((0, 2, 3), keepdims=True); sd = Xtr.std((0, 2, 3), keepdims=True)
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    perm = np.random.RandomState(0).permutation(len(ytr)); nv = len(ytr) // 10
    va, tr = perm[:nv], perm[nv:]
    out = tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in
                (Xtr[tr], ytr[tr].astype(np.int64), Xtr[va], ytr[va].astype(np.int64), Xte, yte.astype(np.int64)))
    _DATA[key] = out
    return out


def tasks_for(name):
    if name == "cifar10":
        return [list(range(2 * i, 2 * i + 2)) for i in range(5)]
    return [list(range(10 * i, 10 * i + 10)) for i in range(10)]


def make_stream(y, tasks, rng, gradual=False):
    """Class-incremental order, one pass. Gradual: samples near each switch are swapped across
    it with a probability that falls linearly from 0.5 at the switch to 0 at 45% of a task."""
    order, bounds = [], []
    for cl in tasks:
        idx = np.where(np.isin(y, cl))[0]
        bounds.append(len(order)); order += list(rng.permutation(idx))
    order = np.array(order)
    if gradual:
        L = bounds[1] - bounds[0]; H = int(0.45 * L)
        for b0 in bounds[1:]:
            for i in range(b0 - H, b0 + H):
                p = 0.5 * (1 - abs(i - b0 + 0.5) / H)
                if rng.rand() < p:
                    j = rng.randint(b0, b0 + H) if i < b0 else rng.randint(b0 - H, b0)
                    order[i], order[j] = order[j], order[i]
    return order, bounds


def fixed_schedule(kind, T, B, bounds, W, rng, share=0.5):
    s = np.zeros(T, int)
    if kind in ("uniform", "lrboost"):
        s[np.round(np.linspace(0, T - 1, B)).astype(int)] += 1
    elif kind == "random":
        s[np.sort(rng.choice(T, B, replace=False))] += 1
    elif kind == "oracle":
        # share of the budget spent in bursts (0.5 in every main-text run; B // 2 keeps those runs exact)
        half = B // 2 if share == 0.5 else int(round(share * B))
        s[np.round(np.linspace(0, T - 1, B - half)).astype(int)] += 1
        sw = bounds[1:]; per = half // len(sw); extra = half - per * len(sw)
        for k, b0 in enumerate(sw):
            ts = b0 + np.arange(min(W, T - b0))
            n = per + (1 if k < extra else 0)
            np.add.at(s, ts[np.round(np.linspace(0, len(ts) - 1, n)).astype(int)], 1)
    return s


class Head(nn.Module):
    def __init__(self, d, C):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, C))
    def forward(self, x): return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.h = nn.Linear(64, C)
    def forward(self, x): return self.h(self.f(x))


DEFAULTS = dict(recent=20, nrec=10, nrep=10, buffer=200, beta_bank=0.5, bank_steps=4000, thr=0.1,
                fast=0.9, slow=0.995, boost=4.0, W_frac=0.05, der_alpha=0.1, der_beta=0.5,
                hazard=None, kappa=3.0, pthr=0.5, V=1.0, Kp=1.0, Kd=0.0, eval_every=1000,
                kq=1.0, Pp=4000, gamma_hat=0.05)


def run(cfg):
    """cfg keys: name, learner, content, sched, rho, lr, seed, split ('val'|'test'), gradual, noise, plus DEFAULTS overrides."""
    c = dict(DEFAULTS); c.update(cfg)
    name, learner, sched, rho, lr, seed = c["name"], c["learner"], c["sched"], c["rho"], c["lr"], c["seed"]
    Xtr, ytr, Xva, yva, Xte, yte = get_data(name, learner)
    Xev, yev = (Xva, yva) if c["split"] == "val" else (Xte, yte)
    if c.get("eval_n"):
        # a fixed subset of the evaluation split, the same for every schedule and seed (CNN runs,
        # to keep each run near a minute on CPU)
        sub = torch.from_numpy(np.random.RandomState(1).permutation(len(yev))[:c["eval_n"]])
        Xev, yev = Xev[sub], yev[sub]
    tasks = tasks_for(name); C = sum(len(t) for t in tasks)
    rng = np.random.RandomState(seed); torch.manual_seed(seed)
    order, bounds = make_stream(ytr.numpy(), tasks, rng, c.get("gradual", False)); T = len(order)
    ystream = ytr[order].clone()
    if c.get("noise", 0) > 0:
        flip = rng.rand(T) < c["noise"]
        ystream[torch.from_numpy(flip)] = torch.from_numpy(rng.randint(0, C, int(flip.sum())))
    model = Head(Xtr.shape[1], C) if learner == "feat" else SmallCNN(C)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    B = int(round(rho * T)); task_len = bounds[1] - bounds[0]; W = max(1, int(c["W_frac"] * task_len))
    fixed = fixed_schedule(sched, T, B, bounds, W, rng, c.get("burst_share", 0.5)) if sched in ("uniform", "random", "oracle", "lrboost") else None
    in_window = np.zeros(T, bool)
    for b0 in bounds[1:]:
        in_window[b0:b0 + W] = True
    need_loss = sched in ("ctrl", "bayes", "rccda", "theory")
    tc_ctrl = None
    if sched == "theory":
        from theory_ctrl import TheoryController
        tc_ctrl = TheoryController(rho, c["thr"], c["kq"], c["Pp"], gamma=c["gamma_hat"], fast=c.get("tfast", 0.98), slow=c.get("tslow", 0.998), T=T)
    # replay state (indices into the stream)
    buf, buf_logits, seen = [], [], 0
    recent = []
    spent, upd_t, curve = 0, [], []
    seen_cls = set()
    # controller state
    m = v = None; floor_acc = 0.0; cap = c["beta_bank"] * rho * c["bank_steps"]; bank = cap
    pc = 0.0; hazard = c["hazard"] or 1.0 / task_len
    Q = 0.0; lmin = None; lprev = None; lwin = []
    is_der = c["content"] == "derpp"
    correct = np.zeros(T, np.int8)
    cache, cache_start, cache_end = None, 0, -1

    # per-task test accuracy at each evaluation, to separate adaptation from retention
    task_masks = [np.isin(yev.numpy(), cl) for cl in tasks]
    task_curve = []

    def evaluate():
        model.eval()
        with torch.no_grad():
            out = torch.cat([model(Xev[i:i + 2000]) for i in range(0, len(yev), 2000)])
        model.train()
        msk = torch.from_numpy(np.isin(yev.numpy(), list(seen_cls)))
        pred = out.argmax(1)
        ok = (pred == yev).numpy()
        task_curve.append([float(ok[task_masks[k]].mean()) for k in range(len(tasks))])
        return (pred[msk] == yev[msk]).float().mean().item(), (pred == yev).float().mean().item()

    for t in range(T):
        i = int(order[t]); seen_cls.add(int(ytr[i]))
        recent.append(t); recent = recent[-c["recent"]:]
        seen += 1
        # reservoir buffer of stream positions; DER++ stores logits at insertion
        ins = None
        if len(buf) < c["buffer"]:
            buf.append(t); ins = len(buf) - 1; buf_logits.append(None)
        else:
            j = rng.randint(seen)
            if j < c["buffer"]:
                buf[j] = t; ins = j
        n_up = 0
        # every incoming sample is first predicted by the current model (online / prequential
        # accuracy, scored against the clean label); no randomness is used here, so the rest of
        # the run is unchanged by this measurement
        if learner == "cnn":
            # the model is unchanged between updates, so predict the next samples in one batch
            # and drop the batch as soon as an update happens
            if cache_end <= t:
                with torch.no_grad():
                    model.eval(); cache = model(Xtr[order[t:t + 64]]); model.train()
                cache_start, cache_end = t, min(T, t + 64)
            logit = cache[t - cache_start:t - cache_start + 1]
        else:
            with torch.no_grad():
                logit = model(Xtr[i:i + 1])
        correct[t] = int(logit.argmax(1).item() == int(ytr[i]))
        if is_der and ins is not None:
            buf_logits[ins] = logit[0].clone()
        if need_loss:
            l = F.cross_entropy(logit, ystream[t:t + 1]).item()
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
                # two-state filter on the incoming loss: stable (exponential, mean = slow average)
                # vs just changed (mean kappa times larger); hazard = 1 / task length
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
            G = c["Kp"] * (lb - lmin) + c["Kd"] * ((lb - lprev) if lprev is not None else 0.0)
            lprev = lb
            Cth = Q + 0.5 * (1 - 2 * rho)
            n_up = 1 if c["V"] * G > Cth else 0
            Q = max(0.0, Q + n_up - rho)
        n_up = int(min(n_up, B - spent))
        if sched == "lrboost":
            f = c["boost"] if in_window[t] else 1.0
            for gp in opt.param_groups: gp["lr"] = lr * f
        for _ in range(n_up):
            ri = [recent[k] for k in rng.randint(len(recent), size=c["nrec"])]
            bi = rng.randint(len(buf), size=c["nrep"]); bj = [buf[k] for k in bi]
            idx = ri + bj
            xb = Xtr[order[idx]]; yb = ystream[idx]
            opt.zero_grad()
            out = model(xb); loss = F.cross_entropy(out, yb)
            if is_der:
                have = [k for k in bi if buf_logits[k] is not None]
                if have:
                    zs = torch.stack([buf_logits[k] for k in have])
                    xs = Xtr[order[[buf[k] for k in have]]]
                    loss = loss + c["der_alpha"] * F.mse_loss(model(xs), zs)
                bi2 = rng.randint(len(buf), size=c["nrep"]); idx2 = [buf[k] for k in bi2]
                loss = loss + c["der_beta"] * F.cross_entropy(model(Xtr[order[idx2]]), ystream[idx2])
            loss.backward(); opt.step()
            spent += 1; upd_t.append(t)
            cache_end = -1
        if t % c["eval_every"] == c["eval_every"] - 1 or t == T - 1:
            curve.append((t,) + evaluate())
    accs = np.array([x[1] for x in curve])
    ut = np.array(upd_t)
    near = float(np.mean(in_window[ut])) if len(ut) else 0.0
    keep = {k: c[k] for k in ("name", "learner", "content", "sched", "rho", "lr", "seed", "split")}
    # online accuracy: whole stream, and the first 20% of each task after a switch (task 1 excluded)
    post = np.zeros(T, bool)
    for b0 in bounds[1:]:
        post[b0:b0 + int(0.2 * task_len)] = True
    nb = 100  # online-accuracy curve in bins of T/100 steps
    edges = np.linspace(0, T, nb + 1).astype(int)
    # adaptation vs retention: at each evaluation, accuracy on the classes of the task under way
    # (new) and on the classes of earlier tasks (old); forgetting = mean over all but the last task
    # of (best accuracy reached on it - final accuracy on it)
    tc = np.array(task_curve); te = np.array([x[0] for x in curve])
    cur = np.searchsorted(np.array(bounds), te, side="right") - 1
    new_acc = float(np.mean([tc[e, cur[e]] for e in range(len(te))]))
    olds = [tc[e, :cur[e]].mean() for e in range(len(te)) if cur[e] > 0]
    old_acc = float(np.mean(olds)) if olds else float("nan")
    forg = []
    for j in range(len(tasks) - 1):
        seen_j = te >= bounds[j]
        forg.append(float(tc[seen_j, j].max() - tc[-1, j]))
    keep.update(new_acc=new_acc, old_acc=old_acc, forgetting=float(np.mean(forg)), task_curve=tc.round(4).tolist())
    keep.update(burst_share=float(c.get("burst_share", 0.5)), W_frac=float(c["W_frac"]))
    keep.update(gradual=bool(c.get("gradual", False)), noise=float(c.get("noise", 0)), T=T, B=B, writes=int(spent),
                anytime=float(accs.mean()), final=float(curve[-1][2]),
                online=float(correct.mean()), online_post=float(correct[post].mean()),
                online_curve=[float(correct[a:b].mean()) for a, b in zip(edges[:-1], edges[1:])],
                frac_near_switch=near,
                window_time_share=float(in_window.mean()), curve=[list(x) for x in curve])
    for k in ("boost", "thr", "bank_steps", "kappa", "pthr", "V", "Kp", "Kd", "kq", "Pp", "gamma_hat"):
        keep[k] = c[k]
    if tc_ctrl is not None:
        keep["bursts"] = tc_ctrl.bursts; keep["final_share"] = tc_ctrl.s
    return keep
