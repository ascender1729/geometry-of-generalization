"""Estimate the local learning coefficient lambda from volume scaling.
V(eps) = vol{ w : L(w) < eps } ~ c * eps^lambda, so lambda = slope of
log V against log eps. Monte Carlo over a box around the minimum.
Expected: L=x^2 -> 1/2; L=(1/2)x^6 (cubic-parameterised) -> 1/6; L=x^2+y^4 -> 3/4."""
import numpy as np

rng = np.random.default_rng(0)
N = 2_000_000

def lam_estimate(loss, dim, box=1.0, eps_grid=None):
    if eps_grid is None:
        eps_grid = np.logspace(-6, -2, 9)
    w = rng.uniform(-box, box, size=(N, dim))
    L = loss(w)
    vols = np.array([(L < e).mean() * (2 * box) ** dim for e in eps_grid])
    slope = np.polyfit(np.log(eps_grid), np.log(vols), 1)[0]
    return slope

cases = [
    ("L = x^2            (regular)   ", lambda w: w[:, 0] ** 2,                 1, 0.5),
    ("L = (1/2) x^6      (singular)  ", lambda w: 0.5 * w[:, 0] ** 6,           1, 1 / 6),
    ("L = x^2 + y^4      (mixed)     ", lambda w: w[:, 0] ** 2 + w[:, 1] ** 4,  2, 0.75),
]
print(f"{'loss':36s} {'lambda_hat':>10s} {'theory':>8s}")
for name, f, d, lam in cases:
    print(f"{name:36s} {lam_estimate(f, d):10.4f} {lam:8.4f}")
