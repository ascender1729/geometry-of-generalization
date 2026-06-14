"""Zhang et al. in miniature: a small two-layer ReLU network (numpy only)
trained on RANDOM labels reaches ~zero training error while test accuracy
stays at chance. The same network on REAL (linearly separable) labels
generalises. Capacity is identical in both runs; only the data changes,
so uniform capacity-based bounds cannot explain the difference."""
import numpy as np

rng = np.random.default_rng(3)
n, d, h = 200, 50, 512                      # samples, input dim, hidden width

def train(y_train, X, Xte, yte, steps=4000, lr=0.05):
    W1 = rng.normal(0, 1 / np.sqrt(d), (d, h)); w2 = rng.normal(0, 1 / np.sqrt(h), h)
    for _ in range(steps):
        Z = np.maximum(X @ W1, 0)
        p = np.tanh(Z @ w2)
        g = (p - y_train) * (1 - p ** 2) / n
        w2 -= lr * Z.T @ g
        W1 -= lr * X.T @ (np.outer(g, w2) * (Z > 0))
    acc = lambda A, yy: (np.sign(np.maximum(A @ W1, 0) @ w2) == yy).mean()
    return acc(X, y_train), acc(Xte, yte)

X = rng.normal(size=(n, d)); Xte = rng.normal(size=(n, d))
w_true = rng.normal(size=d)
y_real, yte_real = np.sign(X @ w_true), np.sign(Xte @ w_true)
y_rand = rng.choice([-1.0, 1.0], size=n)     # labels are pure noise

tr_real, te_real = train(y_real, X, Xte, yte_real)
tr_rand, te_rand = train(y_rand, X, Xte, yte_real)
print(f"real labels  : train acc {tr_real:.2f}, test acc {te_real:.2f}")
print(f"random labels: train acc {tr_rand:.2f}, test acc {te_rand:.2f}  (chance = 0.50)")
