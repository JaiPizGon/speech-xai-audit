"""Detection scores A (localization), B (reference-based), C (reference-free). All take pooled maps or
full maps as documented; nothing here looks at labels, rho or dose."""
import numpy as np
from scipy.stats import rankdata
from .audio import SR, vad
from .explain import HOP

def frame_mask(sample_mask, n_frames, hop=HOP):
    """Sample mask -> STFT frame mask (frame centred at t*hop, +/- 200 samples)."""
    out = np.zeros(n_frames, bool)
    idx = np.flatnonzero(sample_mask)
    if len(idx):
        lo, hi = idx[0], idx[-1]
        c = np.arange(n_frames) * hop
        out = (c + 200 >= lo) & (c - 200 <= hi)
    return out

def auroc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    n = len(pos)
    return (r[:n].sum() - n * (n + 1) / 2) / (n * len(neg))

def score_A(rel_t, fmask, n_perm=200, rng=None):
    """rel_t: |relevance| summed over frequency per frame. Returns mass, auroc and the percentile rank of
    mass and auroc against circularly shifted (area-matched) masks."""
    rel_t = np.abs(rel_t) / max(np.abs(rel_t).sum(), 1e-20)
    rng = rng or np.random.default_rng(0)
    f = lambda m: (rel_t[m].sum(), auroc(rel_t[m], rel_t[~m]))
    mass, au = f(fmask)
    sh = rng.integers(1, len(fmask), n_perm)
    nul = np.array([f(np.roll(fmask, k)) for k in sh])
    return dict(mass=mass, auroc=au, p_mass=(1 + (nul[:, 0] >= mass).sum()) / (n_perm + 1),
                p_auroc=(1 + (nul[:, 1] >= au).sum()) / (n_perm + 1))

def cosine_distance(P, Q):
    """Mean over segments of 1 - cosine between flattened maps. P,Q (N,F,T)."""
    a, b = P.reshape(len(P), -1), Q.reshape(len(Q), -1)
    return float(np.mean(1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-20)))

def marginals(P):
    """time (N,T) and freq (N,F) marginal relevance."""
    return P.sum(1), P.sum(2)

SUMMARIES = ["outside_speech", "time_entropy", "freq_entropy", "freq_centroid", "hf_frac", "lf_frac"]

def summaries(P, speech):
    """C. P (N,F,T) normalised; speech (N,T) bool/frac per pooled time bin. Returns (N,6)."""
    t, f = marginals(P)
    F = np.arange(P.shape[1]) / P.shape[1]
    ent = lambda q: -(q * np.log(q + 1e-12)).sum(1) / np.log(q.shape[1])
    return np.stack([1 - (t * speech).sum(1), ent(t), ent(f), (f * F).sum(1),
                     f[:, P.shape[1] // 2:].sum(1), f[:, : max(1, P.shape[1] // 16)].sum(1)], 1)

def pooled_speech(x, tb=50):
    a = vad(x).astype(float)
    return np.array([c.mean() for c in np.array_split(a, tb)])
