"""Exact McNemar power via the joint trinomial of (b, c); independent of the proposal's conditional decomposition."""
import numpy as np, sys
from scipy.stats import binom
from scipy.special import gammaln
from functools import lru_cache
@lru_cache(None)
def rej(K, alpha):
    b = np.arange(K + 1)[:, None]; c = np.arange(K + 1)[None, :]
    D = b + c
    p = np.minimum(1.0, 2 * binom.cdf(np.minimum(b, c), np.maximum(D, 1), 0.5))
    p[D == 0] = 1.0
    return (p <= alpha) & (D <= K)
def power(n, psi, delta, alpha):
    pc, pb = (psi + delta) / 2, (psi - delta) / 2
    if pb < -1e-12: return 0.0
    K = min(n, int(binom.ppf(1 - 1e-9, n, psi)) + 2)
    b = np.arange(K + 1)[:, None]; c = np.arange(K + 1)[None, :]
    m = n - b - c
    ok = m >= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = gammaln(n + 1) - gammaln(b + 1) - gammaln(c + 1) - gammaln(np.where(ok, m, 0) + 1) \
             + np.where(b > 0, b * np.log(max(pb, 1e-300)), 0) + c * np.log(pc) + np.where(ok, m, 0) * np.log1p(-psi)
    P = np.where(ok, np.exp(lp), 0)
    if pb <= 1e-12: P[1:, :] = 0
    return P[rej(K, alpha)].sum()
def mde(n, psi, alpha):
    for d in np.arange(0.005, psi + 1e-9, 0.005):
        if power(n, psi, d, alpha) >= 0.8: return f"{100*d:.1f}"
    return "-"
cells = [("knowledge", (200, 60, 30), (0.075, 0.19, 0.34)), ("commonsense", (400, 120, 60), (0.05, 0.058, 0.10, 0.16)),
         ("math", (150, 60, 30), (0.20, 0.31, 0.38)), ("multilingual", (300, 180, 90), (0.20, 0.31)),
         ("whole", (1050, 420, 210), (0.124, 0.32))]
for cap, ns, psis in cells:
    for psi in psis:
        print(cap, psi, " | ".join(f"n={n}: {mde(n, psi, .05)}/{mde(n, psi, .0025)}" for n in ns), flush=True)
print("floor test")
for pf in (0.033, 0.10):
    row = []
    for pq in (0.075, 0.10, 0.20, 0.31):
        a, b = pq * (1 - pf), pf * (1 - pq)
        nmin = next((n for n in range(10, 1201, 5) if power(n, a + b, a - b, 0.05) >= 0.8), None)
        row.append(f"pq {pq}: {nmin}")
    print(pf, row, flush=True)
# sanity: normal approx vs ch3 Table 3.9 at n=200 psi=.05
print("normal approx n=200 psi=.05:", round(100*2.8016*np.sqrt(.05/200),1))
