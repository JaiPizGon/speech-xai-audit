import numpy as np
from .scores import auroc

def speaker_auroc(score, y):
    s = np.array([score[q] for q in y]); l = np.array([y[q] for q in y])
    return auroc(s[l == 1], s[l == 0])

def reliance_ci(al, co, y, n=2000, seed=0):
    """Aligned minus conflicting AUROC, speaker-stratified paired bootstrap."""
    rng = np.random.default_rng(seed)
    P = [q for q in y if y[q]]; N = [q for q in y if not y[q]]
    f = lambda p, m: auroc(np.array([al[q] for q in p]), np.array([al[q] for q in m])) - \
        auroc(np.array([co[q] for q in p]), np.array([co[q] for q in m]))
    b = [f(rng.choice(P, len(P)), rng.choice(N, len(N))) for _ in range(n)]
    return f(P, N), float(np.percentile(b, 5)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
