"""Speculative sampling acceptance rule: draft token x ~ q is accepted with prob
min(1, p(x)/q(x)); on rejection resample from norm(max(p - q, 0)). The result is
distributed exactly as p, whatever q is. Checked here by Monte Carlo on a 5-token vocab."""
import numpy as np

rng = np.random.default_rng(0)
p = np.array([0.40, 0.25, 0.20, 0.10, 0.05])     # target model
q = np.array([0.10, 0.40, 0.20, 0.20, 0.10])     # draft model (deliberately poor)


def one_step():
    x = rng.choice(5, p=q)
    if rng.random() < min(1.0, p[x] / q[x]):
        return x, True
    r = np.maximum(p - q, 0); r /= r.sum()
    return rng.choice(5, p=r), False


n = 200_000
out = [one_step() for _ in range(n)]
freq = np.bincount([o[0] for o in out], minlength=5) / n
print("target p   :", p)
print("empirical  :", freq.round(3))
print("acceptance rate:", round(np.mean([o[1] for o in out]), 3), "(theory 1 - TV(p, q) =", round(1 - 0.5 * np.abs(p - q).sum(), 3), ")")
