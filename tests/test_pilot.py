import numpy as np
from sxa import pilot, assign

class FakeCorpus:
    def __init__(s, n=20, k=4, d=8):
        s.speakers = [f"S{i:02d}" for i in range(n)]
        s.label = {q: i % 2 for i, q in enumerate(s.speakers)}
        s.spk = np.repeat(s.speakers, k); s.idx = {q: np.flatnonzero(s.spk == q) for q in s.speakers}
        r = np.random.default_rng(0); y = np.array([s.label[q] for q in s.spk])
        s.E = r.normal(size=(len(s.spk), 13, d)).astype("float32"); s.E[y == 1, :, 0] += 1

def emb_of(c): return {"clean": c.E, "L1_0": c.E + 5}
SPEC = dict(art="L1", dose=0, rho=1.0, linked="PD")

def test_training_excludes_heldout_speakers():
    c = FakeCorpus(); folds = assign.speaker_folds(c.label, 5, 1)
    for f in range(5):
        tr = [s for s in c.speakers if folds[s] != f]
        _, _, sp, z = pilot.build_training(c, emb_of(c), tr, SPEC, 1, folds)
        assert set(sp) == set(tr) and not set(z) & {s for s in c.speakers if folds[s] == f}

def test_planted_embeddings_follow_assignment():
    c = FakeCorpus(); folds = assign.speaker_folds(c.label, 5, 1); tr = c.speakers
    for linked in ("PD", "HC"):
        E, y, sp, z = pilot.build_training(c, emb_of(c), tr, {**SPEC, "linked": linked}, 1, folds)
        for s in tr:
            src = c.E[c.idx[s]] + (5 if z[s] else 0)
            assert np.allclose(E[sp == s], src) and z[s] == int((c.label[s] == 1) == (linked == "PD"))

def test_heldout_change_does_not_change_model():
    """Perturbing held-out speakers' embeddings must not change the trained fold model."""
    c = FakeCorpus(); e1 = emb_of(c); m1, folds = pilot.train_run(c, e1, None, 3, 5)
    c2 = FakeCorpus(); ho = [s for s in c2.speakers if folds[s] == 0]
    for s in ho: c2.E[c2.idx[s]] += 100
    m2, f2 = pilot.train_run(c2, emb_of(c2), None, 3, 5)
    a, b = m1[0]["head"].state_dict(), m2[0]["head"].state_dict()
    assert folds == f2 and m1[0]["layer"] == m2[0]["layer"] and all((a[k] == b[k]).all() for k in a)

def test_rho_balanced_within_folds():
    c = FakeCorpus(40); folds = assign.speaker_folds(c.label, 5, 2)
    z = pilot.build_training(c, emb_of(c), c.speakers, {**SPEC, "rho": .5}, 2, folds)[3]
    for f in range(5):
        for k in (0, 1):
            assert sum(z[s] for s in c.speakers if folds[s] == f and c.label[s] == k) == 2
