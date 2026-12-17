"""A controller whose burst size comes from Proposition 3 (burst then floor).

At each step it sees only the loss on the incoming sample. It keeps a fast and a slow running
average of that loss; their ratio minus one, e = m/v - 1, is its estimate of a jump D measured
against the loss level. Proposition 3 says the best burst after a jump D, with drift q over a
period of P steps and b = rho * P updates, is the smallest m with
    D (1 - gamma)^m (1 + (b - m - 1) gamma) <= q P,
and zero when the jump is small relative to the drift. The controller plugs in D / (qP) = e / kq,
where kq (the drift accumulated over a period, in units of the loss level) is set on validation
streams, as are the detection threshold thr and the period P.

Budget: a share s of the rate rho is saved in a bank (capacity b) for bursts and the rest is spent
as an even floor. After each detected change, s moves toward the burst share the formula asked
for (m*/b), so a stream whose changes call for no burst drifts toward evenly spaced updates;
savings that overflow a full bank are spent on the floor and lower s, so nothing is hoarded.
"""


def burst_size(x, b, gamma):
    """Smallest m in 0..b-1 with x (1-gamma)^m (1 + (b-m-1) gamma) <= 1, else b (x = D / (qP))."""
    a = 1.0 - gamma
    for m in range(int(b)):
        if x * a ** m * (1 + (b - m - 1) * gamma) <= 1.0:
            return m
    return int(b)


class TheoryController:
    def __init__(self, rho, thr, kq, P, gamma=0.05, fast=0.98, slow=0.998, s0=0.5, s_min=0.0, s_max=0.9, refractory=0.5, T=None):
        self.rho, self.thr, self.kq, self.gamma = rho, thr, kq, gamma
        self.fast, self.slow = fast, slow
        self.b = max(1, int(round(rho * P)))
        self.cap = float(self.b)
        self.P = P
        self.s, self.s_min, self.s_max = s0, s_min, s_max
        self.m = self.v = None
        self.floor_acc = 0.0
        self.bank = self.cap * s0
        self.pending = 0
        self.armed = True
        # no detection before the averages settle (the first refractory gap), nor within one gap of the last
        self.refr = int(refractory * P); self.last = 0; self.t = 0
        self.bursts = []  # (step, e, m*) for each detected change
        self.T = T; self.drain_acc = 0.0

    def step(self, l, t=None):
        if self.m is None:
            self.m = self.v = l
        self.m = self.fast * self.m + (1 - self.fast) * l
        self.v = self.slow * self.v + (1 - self.slow) * l
        ratio = self.m / (self.v + 1e-8)
        self.floor_acc += self.rho * (1 - self.s)
        self.bank += self.rho * self.s
        if self.bank > self.cap:
            # unused savings go to the floor, and less is saved from now on
            self.floor_acc += self.bank - self.cap
            self.bank = self.cap
            self.s = max(self.s_min, self.s * (1 - 1.0 / self.P))
        n = int(self.floor_acc); self.floor_acc -= n
        self.t += 1
        if self.armed and self.pending == 0 and self.t - self.last >= self.refr and ratio > 1 + self.thr:
            e = ratio - 1
            ms = burst_size(e / self.kq, self.b, self.gamma)
            self.pending = min(ms, int(self.bank))
            self.s = min(self.s_max, max(self.s_min, 0.7 * self.s + 0.3 * ms / self.b))
            self.armed = False; self.last = self.t
            self.bursts.append((t, round(e, 3), int(ms)))
        elif not self.armed and ratio < 1 + self.thr / 2:
            self.armed = True
        if self.pending > 0 and self.bank >= 1:
            self.bank -= 1; self.pending -= 1; n += 1
        # the budget is fixed over a known horizon: over the last bank / rho steps, spend the savings
        # at an extra rate rho so that the whole budget is used, as every other schedule's is
        if self.T is not None and self.pending == 0 and self.bank >= 1 and (self.T - self.t) <= self.bank / self.rho:
            self.drain_acc += self.rho
            if self.drain_acc >= 1:
                self.drain_acc -= 1; self.bank -= 1; n += 1
        return n
