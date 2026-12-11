"""Speaker-grouped folds and per-speaker artifact assignment."""
import numpy as np

def speaker_folds(y, k, seed):
    """Class-stratified speaker folds. y: dict speaker->0/1. Returns dict speaker->fold."""
    rng = np.random.default_rng(seed)
    out, off = {}, 0
    for c in (0, 1):
        s = sorted(q for q in y if y[q] == c)
        rng.shuffle(s)
        for i, q in enumerate(s):
            out[q] = (i + off) % k
        off += len(s)
    return out

def assign_artifact(y, speakers, rho, linked, seed):
    """Presence per speaker. linked='PD': P(z=1|PD)=rho, P(z=1|HC)=1-rho; reversed for 'HC'.
    Counts are exact up to rounding, within the given speaker group (a training set or a fold)."""
    rng = np.random.default_rng(seed)
    z = {}
    for c in (0, 1):
        s = sorted(q for q in speakers if y[q] == c)
        rng.shuffle(s)
        p = rho if (c == 1) == (linked == "PD") else 1 - rho
        n = len(s) * p
        k = int(np.floor(n)) + int(rng.random() < n - np.floor(n))
        for i, q in enumerate(s):
            z[q] = int(i < k)
    return z

def test_roles(y, speakers, linked):
    """z for clean / aligned / conflicting versions of the same test speakers."""
    al = {q: int((y[q] == 1) == (linked == "PD")) for q in speakers}
    return {"clean": {q: 0 for q in speakers}, "aligned": al, "conflicting": {q: 1 - v for q, v in al.items()}}
