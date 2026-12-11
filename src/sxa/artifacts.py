"""Planted artifacts. Each returns (audio, time_mask) with time_mask a bool sample mask
(None for diffuse). Realisations are seeded by (artifact, speaker, segment, realisation) and NOT by dose,
label, rho or role, so dose levels and clean/aligned/conflicting versions are paired."""
import numpy as np
from .audio import SR, speech_rms, lowpass_fir, stable_seed

LOCALIZED = {"L1", "L1f", "L2", "L2c"}
DIFFUSE = {"D1", "D2", "D3"}
# Dose is in the stated unit; None is the zero dose (artifact absent).
UNITS = {"L1": "dB re active-speech RMS", "L1f": "dB re active-speech RMS", "L2": "s silence",
         "D1": "Hz cutoff", "D2": "dB noise re active-speech RMS", "D3": "dB gain"}
BURST_S = 0.100

def _ramp(n, r=80):
    w = np.ones(n)
    k = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
    w[:r] = k
    w[-r:] = k[::-1]
    return w

def rng_for(art, spk, seg, real):
    return np.random.default_rng(stable_seed(art, spk, seg, real))

def plant(x, art, dose, spk, seg, real=0):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if dose is None:
        return x.astype(np.float32), (np.zeros(n, bool) if art in LOCALIZED else None)
    rng = rng_for(art, spk, seg, real)
    if art in ("L1", "L1f"):
        m = int(BURST_S * SR)
        pos = rng.integers(0, n - m)          # drawn even for L1f to keep the noise stream aligned
        noise = rng.standard_normal(m) * _ramp(m)
        if art == "L1f":
            pos = int(0.5 * SR)
        y = x.copy()
        y[pos: pos + m] += noise / noise.std() * speech_rms(x) * 10 ** (dose / 20)
        mask = np.zeros(n, bool)
        mask[pos: pos + m] = True
        return y.astype(np.float32), mask
    if art == "D1":
        return lowpass_fir(x, dose).astype(np.float32), None
    if art == "D2":
        return (x + rng.standard_normal(n) * speech_rms(x) * 10 ** (dose / 20)).astype(np.float32), None
    if art == "D3":
        return (x * 10 ** (dose / 20)).astype(np.float32), None
    if art in ("L2", "L2c"):
        # Fixed-length window: insert dose seconds of digital silence at a random point and truncate
        # the tail, so duration is unchanged. L2c (control) removes the same tail instead of inserting
        # an interior gap: the final dose seconds are silenced, matching silent duration only.
        k = int(dose * SR)
        pos = rng.integers(int(0.5 * SR), n - k - int(0.5 * SR))
        y = np.zeros(n)
        mask = np.zeros(n, bool)
        if art == "L2":
            y[:pos] = x[:pos]
            y[pos + k:] = x[pos: n - k]
            mask[pos: pos + k] = True
        else:
            y[: n - k] = x[: n - k]
            mask[n - k:] = True
        return y.astype(np.float32), mask
    raise ValueError(art)
