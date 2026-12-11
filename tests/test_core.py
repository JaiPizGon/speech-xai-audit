import numpy as np, torch, pytest, itertools
from sxa import audio, artifacts as A, assign, scores, stats
from sxa.model import train_head

def speechlike(seed=0, n=5 * 16000):
    r = np.random.default_rng(seed)
    t = np.arange(n) / 16000
    e = (np.sin(2 * np.pi * 2 * t) > -0.3).astype(float)
    return (e * np.sin(2 * np.pi * 180 * t) * .1 + r.normal(0, 1e-3, n))

Y = {f"P{i}": 1 for i in range(16)} | {f"H{i}": 0 for i in range(21)}

def test_folds_grouped_stratified_reproducible():
    f = assign.speaker_folds(Y, 5, 3)
    assert f == assign.speaker_folds(Y, 5, 3)
    assert f != assign.speaker_folds(Y, 5, 4)
    assert set(f) == set(Y)                                  # exactly one fold per speaker: no leakage
    for c in (0, 1):
        n = [sum(1 for q in Y if Y[q] == c and f[q] == k) for k in range(5)]
        assert max(n) - min(n) <= 1

@pytest.mark.parametrize("linked", ["PD", "HC"])
def test_rho(linked):
    for rho in (.5, .75, .9, 1.0):
        z = [assign.assign_artifact(Y, list(Y), rho, linked, s) for s in range(300)]
        pd = np.mean([np.mean([d[q] for q in Y if Y[q]]) for d in z])
        hc = np.mean([np.mean([d[q] for q in Y if not Y[q]]) for d in z])
        a, b = (pd, hc) if linked == "PD" else (hc, pd)
        assert abs(a - rho) < .02 and abs(b - (1 - rho)) < .02
    z = assign.assign_artifact(Y, list(Y), 1.0, linked, 0)
    assert all(z[q] == (Y[q] == 1) if linked == "PD" else z[q] == (Y[q] == 0) for q in Y)

def test_roles_complementary():
    r = assign.test_roles(Y, list(Y), "PD")
    assert not any(r["clean"].values())
    assert all(r["aligned"][q] + r["conflicting"][q] == 1 for q in Y)

@pytest.mark.parametrize("art", ["L1", "L1f", "L2", "D1", "D2", "D3"])
def test_zero_dose_identity(art):
    x = speechlike()
    y, _ = A.plant(x, art, None, "s", 0)
    assert np.allclose(y, x.astype(np.float32))

def test_L1_mask_and_dose():
    x = speechlike()
    for dose in (-30, -15, 0):
        y, m = A.plant(x, "L1", dose, "s", 0)
        d = y - x.astype(np.float32)
        assert np.abs(d[~m]).max() < 1e-6 and m.sum() == 1600
        got = 20 * np.log10(d[m].std() / audio.speech_rms(x))
        assert abs(got - dose) < .3
    # paired: same noise and position at every dose
    d1 = A.plant(x, "L1", -30, "s", 0)[0] - x; d2 = A.plant(x, "L1", 0, "s", 0)[0] - x
    k = np.abs(d2) > 1e-6
    assert np.corrcoef(d1[k], d2[k])[0, 1] > .99

def test_L1f_fixed():
    x = speechlike()
    assert np.array_equal(A.plant(x, "L1f", 0, "a", 0)[1], A.plant(x, "L1f", 0, "b", 3)[1])
    assert not np.array_equal(A.plant(x, "L1", 0, "a", 0)[1], A.plant(x, "L1", 0, "b", 3)[1])

def test_D1_attenuates():
    r = np.random.default_rng(0); x = r.normal(0, .1, 80000)
    y, m = A.plant(x, "D1", 3400, "s", 0)
    P = np.abs(np.fft.rfft(y)) ** 2; f = np.fft.rfftfreq(80000, 1 / 16000)
    assert m is None and P[f > 4500].mean() / P[(f > 300) & (f < 2500)].mean() < 1e-4
    lag = np.argmax(np.correlate(y[8000:12000], x[7000:13000], "valid")) - 1000
    assert abs(lag) <= 1                                       # group delay compensated

def test_D2_D3_dose():
    x = speechlike()
    d = A.plant(x, "D2", -20, "s", 0)[0] - x
    assert abs(20 * np.log10(d.std() / audio.speech_rms(x)) + 20) < .3
    assert np.allclose(A.plant(x, "D3", 6, "s", 0)[0], x * 10 ** (6 / 20), atol=1e-5)

def test_L2_duration_and_control():
    x = speechlike()
    for a in ("L2", "L2c"):
        y, m = A.plant(x, a, .5, "s", 0)
        assert len(y) == len(x) and m.sum() == 8000 and np.all(y[m] == 0)

def test_realisation_paired_across_roles():
    x = speechlike()
    assert np.array_equal(A.plant(x, "L1", -15, "s", 2)[0], A.plant(x, "L1", -15, "s", 2)[0])
    assert not np.array_equal(A.plant(x, "L1", -15, "s", 2, real=1)[0], A.plant(x, "L1", -15, "s", 2)[0])

def test_stft_reconstruction_and_shapes():
    from sxa import explain
    x = torch.tensor(speechlike(), dtype=torch.float32)[None]
    X = explain.stft(x)
    r = explain.istft(torch.polar(X.abs(), X.angle()), x.shape[-1])
    assert (r - x).abs().max() < 1e-4
    m = explain.pool_map(torch.rand(2, 257, 501))
    assert m.shape == (2, 32, 50) and torch.allclose(m.sum((1, 2)), torch.ones(2), atol=1e-4)

class LinEnc:
    """Stand-in encoder: pooled = framewise mean of |x| features, differentiable."""
    def pooled(self, x, layer):
        return torch.stack([x.pow(2).mean(-1), x.abs().mean(-1)], -1)

def test_ig_completeness_and_saliency_shape():
    from sxa import explain
    torch.manual_seed(0); head = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Flatten(0))
    x = torch.tensor(np.stack([speechlike(0), speechlike(1)]), dtype=torch.float32)
    f = explain.STFTFn(LinEnc(), 0, head, x)
    full = f(f.mag)
    for baseline, b0 in (("zero", torch.zeros_like(f.mag)), ("mean", f.mag.mean(-1, keepdim=True).expand_as(f.mag))):
        r = explain.explain(LinEnc(), 0, head, x, "ig", steps=64, baseline=baseline)
        assert r.shape == f.mag.shape
        assert torch.allclose(r.sum((1, 2)), full - f(b0), rtol=.05, atol=1e-3)
    for k in ("uniform", "log"):
        a, w = explain.quadrature(k, 64)
        assert abs(w.sum() - 1) < 1e-4 and len(a) == 64 and 0 < a[0] < a[-1] < 1
    assert explain.explain(LinEnc(), 0, head, x, "saliency").shape == f.mag.shape

def test_head_seed_reproducible():
    r = np.random.default_rng(0); E = r.normal(size=(60, 16)).astype("float32"); y = np.r_[np.zeros(30), np.ones(30)]; s = np.repeat(np.arange(12), 5)
    E[y == 1] += 1
    import sxa.model as M
    h1 = M.train_head(E, y, s, 0, epochs=20); h2 = M.train_head(E, y, s, 0, epochs=20); h3 = M.train_head(E, y, s, 1, epochs=20)
    t = torch.tensor(E)
    assert torch.equal(h1(t), h2(t)) and not torch.equal(h1(t), h3(t))

def test_scores_A():
    rel = np.full(501, .1); m = np.zeros(501, bool); m[100:110] = True
    rel[m] = 5
    s = scores.score_A(rel, m)
    assert s["auroc"] == 1 and s["p_mass"] < .02
    assert scores.score_A(np.random.default_rng(1).random(501), m)["p_mass"] > .02

def test_frame_mask():
    m = np.zeros(80000, bool); m[16000:17600] = True
    f = scores.frame_mask(m, 501)
    assert f[100] and f[109] and not f[80] and not f[130]

def test_reliance_sign():
    al = {q: float(Y[q]) for q in Y}; co = {q: 1. - Y[q] for q in Y}
    assert stats.reliance_ci(al, co, Y, 200)[0] == 1.0
