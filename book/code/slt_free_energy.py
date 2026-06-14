"""Numerically verify Watanabe's free energy formula F_n ~ n L_n + lambda log n
for the cubically parameterised Gaussian p(x|mu) = N(x; mu^3, 1), prior N(0,1).
At mu0=0 the model is singular (lambda = 1/6); at mu0=2 it is regular (1/2).
We compute F_n = -log Z_n by quadrature and fit the slope of F_n - n L_n(mu0)
against log n. Also solves the phase-transition equation n*/log n* = 90."""
import numpy as np
from scipy.optimize import brentq

rng = np.random.default_rng(1)
mu_grid = np.linspace(-6, 6, 40001)
dmu = mu_grid[1] - mu_grid[0]
log_prior = -0.5 * mu_grid**2 - 0.5 * np.log(2 * np.pi)

def free_energy(x):
    n = len(x)
    # log prod_i p(x_i | mu) = -n/2 log 2pi - (1/2) sum_i (x_i - mu^3)^2
    sq = ((x[:, None] - mu_grid[None, :] ** 3) ** 2).sum(0)
    log_integrand = log_prior - 0.5 * n * np.log(2 * np.pi) - 0.5 * sq
    m = log_integrand.max()
    return -(m + np.log(np.exp(log_integrand - m).sum() * dmu))

def slope_for(mu0, ns, reps=20):
    # average over data draws: the O_p(1) remainder fluctuates per draw, so a
    # single draw biases the slope fit; its mean is a constant and drops out.
    rows = []
    for n in ns:
        vals = []
        for _ in range(reps):
            x = rng.normal(mu0 ** 3, 1.0, size=n)
            Ln = 0.5 * np.log(2 * np.pi) + 0.5 * np.mean((x - mu0 ** 3) ** 2)
            vals.append(free_energy(x) - n * Ln)
        rows.append(np.mean(vals))
    return np.polyfit(np.log(ns), rows, 1)[0]

ns = np.array([200, 400, 800, 1600, 3200, 6400])
print(f"mu0=0 (singular): slope of F_n - nL_n vs log n = {slope_for(0.0, ns):.4f}  (theory 1/6 = 0.1667)")
print(f"mu0=2 (regular) : slope = {slope_for(2.0, ns):.4f}  (theory 1/2 = 0.5000)")

# Phase transition: 0.3n + 20 log n = 0.5n + 2 log n  =>  n/log n = 90
nstar = brentq(lambda n: n / np.log(n) - 90.0, 10, 5000)
print(f"phase transition n* (n/log n = 90): {nstar:.1f}  (lecture value ~570)")
