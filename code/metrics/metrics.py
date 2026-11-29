"""Evaluation metrics for generative models: IS, FID, KID, precision / recall.

All functions take features (N, D) or class probabilities (N, C) as NumPy / torch arrays; the feature
extractor is separate (see metrics_exp.py). Real FID uses Inception-v3 pool features (D = 2048);
the formulas are the same for any extractor.
"""
import numpy as np
import torch
from scipy import linalg


def inception_score(probs, splits=10, eps=1e-12):
    """IS = exp( E_x KL( p(y|x) || p(y) ) ). probs: (N, C) softmax outputs of a classifier on the samples.
    Computed on `splits` chunks and averaged, as in the original paper."""
    scores = []
    for p in np.array_split(probs, splits):
        py = p.mean(0, keepdims=True)                                   # marginal p(y)
        kl = (p * (np.log(p + eps) - np.log(py + eps))).sum(1)          # KL(p(y|x) || p(y)) per sample
        scores.append(np.exp(kl.mean()))
    return float(np.mean(scores)), float(np.std(scores))


def gaussian_stats(feats):
    """Mean and covariance of the features: FID fits one Gaussian to each set."""
    feats = np.asarray(feats, dtype=np.float64)
    return feats.mean(0), np.cov(feats, rowvar=False)


def frechet_distance(mu1, s1, mu2, s2):
    """Frechet (2-Wasserstein) distance between N(mu1, s1) and N(mu2, s2):
        ||mu1 - mu2||^2 + Tr(s1 + s2 - 2 (s1 s2)^{1/2})"""
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():                  # nearly singular product: add a small ridge
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = covmean.real                              # tiny imaginary parts from numerical error
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def fid(feats_a, feats_b):
    return frechet_distance(*gaussian_stats(feats_a), *gaussian_stats(feats_b))


def kid(feats_a, feats_b, subsets=50, subset_size=1000, seed=0):
    """Kernel Inception Distance: unbiased MMD^2 with the cubic polynomial kernel
    k(x, y) = (x.y / d + 1)^3, averaged over random subsets. Unbiased, so small N is fine."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(feats_a, np.float64), np.asarray(feats_b, np.float64)
    d = a.shape[1]
    m = min(subset_size, len(a), len(b))
    vals = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        mmd = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
               - 2 * kxy.mean())
        vals.append(mmd)
    return float(np.mean(vals)), float(np.std(vals))


def _knn_radius(x, k):
    """Distance from each point to its k-th nearest neighbour within the same set (itself excluded)."""
    d = torch.cdist(x, x)
    return d.kthvalue(k + 1, dim=1).values            # k + 1: the smallest distance is the point itself (0)


def precision_recall(real, fake, k=3):
    """Improved precision / recall (Kynkaanniemi et al. 2019). Each set's manifold = union of balls around
    its points, radius = distance to the k-th nearest neighbour.
    precision = fraction of fake samples inside the real manifold   (are samples realistic?)
    recall    = fraction of real samples inside the fake manifold   (is the data covered?)"""
    real = torch.as_tensor(np.asarray(real), dtype=torch.float32)
    fake = torch.as_tensor(np.asarray(fake), dtype=torch.float32)
    r_real, r_fake = _knn_radius(real, k), _knn_radius(fake, k)
    d = torch.cdist(fake, real)                                    # (N_fake, N_real)
    precision = (d <= r_real.unsqueeze(0)).any(1).float().mean().item()
    recall = (d.T <= r_fake.unsqueeze(0)).any(1).float().mean().item()
    return precision, recall
