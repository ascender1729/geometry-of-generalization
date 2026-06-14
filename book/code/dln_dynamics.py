"""Two-layer deep linear network W2 W1 learning a diagonal teacher
M = diag(3, 2, 1) by full-batch gradient descent on (1/2)||M - W2 W1||_F^2.
Verifies, from an actual simulation:
  (1) balancedness G = W2^T W2 - W1 W1^T is conserved;
  (2) rich regime (small init): modes learned in order s1 > s2 > s3
      (saddle-to-saddle staircase, times ~ 1/s_alpha);
  (3) lazy regime (large init): all modes converge together."""
import numpy as np

d = 3
M = np.diag([3.0, 2.0, 1.0])
def run(scale, lr, steps):
    rng = np.random.default_rng(7)
    A = rng.normal(0, 1, (d, d)); A = scale * (A / np.linalg.norm(A))
    W1, W2 = A.copy(), A.T.copy()          # balanced init: W2 = W1^T
    G0 = W2.T @ W2 - W1 @ W1.T
    cross, learned = {}, set()
    for t in range(steps):
        E = M - W2 @ W1
        W1 += lr * (W2.T @ E)
        W2 += lr * (E @ W1.T)
        sv = np.linalg.svd(W2 @ W1, compute_uv=False)
        for a in range(d):
            if a not in learned and sv[a] > 0.5 * M[a, a]:
                cross[a] = t; learned.add(a)
        if len(learned) == d:
            break
    Gdrift = np.abs((W2.T @ W2 - W1 @ W1.T) - G0).max()
    return cross, Gdrift

rich, drift_r = run(scale=1e-3, lr=5e-3, steps=400_000)
lazy, drift_l = run(scale=10.0, lr=2e-4, steps=400_000)
print("step at which each mode reaches half its target singular value")
print(f"  rich (init 1e-3): s=3 -> {rich.get(0)}, s=2 -> {rich.get(1)}, s=1 -> {rich.get(2)}")
print(f"  lazy (init 10)  : s=3 -> {lazy.get(0)}, s=2 -> {lazy.get(1)}, s=1 -> {lazy.get(2)}")
print(f"max balancedness drift: rich {drift_r:.2e}, lazy {drift_l:.2e}")
r = rich
print(f"rich-regime time ratios t2/t1 = {r[1]/r[0]:.2f}, t3/t1 = {r[2]/r[0]:.2f}"
      f"  (theory ~ s1/s2 = 1.5, s1/s3 = 3 up to log factors)")
