"""Ring all-reduce simulated with numpy: N workers, each holds a vector; after
reduce-scatter (N-1 steps) and all-gather (N-1 steps) every worker holds the sum.
Each worker sends 2(N-1)/N of the vector in total, independent of N."""
import numpy as np


def ring_allreduce(xs):
    N = len(xs)
    chunks = [np.array_split(x.copy(), N) for x in xs]       # chunks[worker][chunk]
    sent = 0
    # reduce-scatter: at step k, worker i sends chunk (i - k) % N to worker i+1, which adds it
    for k in range(N - 1):
        msgs = [(i, (i - k) % N, chunks[i][(i - k) % N].copy()) for i in range(N)]
        for i, c, data in msgs:
            chunks[(i + 1) % N][c] += data
            sent += data.size
    # now worker i owns the full sum of chunk (i + 1) % N
    # all-gather: pass the finished chunks around the ring
    for k in range(N - 1):
        msgs = [(i, (i + 1 - k) % N, chunks[i][(i + 1 - k) % N].copy()) for i in range(N)]
        for i, c, data in msgs:
            chunks[(i + 1) % N][c] = data
            sent += data.size
    return [np.concatenate(c) for c in chunks], sent / N


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for N in (2, 4, 8):
        xs = [rng.normal(size=1000) for _ in range(N)]
        out, per_worker = ring_allreduce(xs)
        ok = all(np.allclose(o, sum(xs)) for o in out)
        print(f"N={N}: correct={ok}, sent per worker = {per_worker:.0f} "
              f"(theory 2(N-1)/N * 1000 = {2 * (N - 1) / N * 1000:.0f})")
