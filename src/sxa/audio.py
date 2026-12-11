"""Loading, harmonisation, VAD and segmentation. Planting happens AFTER this module."""
import hashlib
import numpy as np, soundfile as sf
from scipy.signal import resample_poly, firwin, fftconvolve
from math import gcd

SR = 16000
SEG_S = 5.0

def stable_seed(*parts):
    """Seed stable across processes (unlike hash())."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")

def load_raw(path):
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    return x.mean(1), sr

def resample(x, sr, target=SR):
    if sr == target:
        return x
    g = gcd(int(sr), target)
    return resample_poly(x, target // g, int(sr) // g)

def lowpass_fir(x, cutoff, sr=SR, numtaps=513):
    """Linear-phase FIR, group delay compensated, same length."""
    if cutoff >= sr / 2:
        return x.copy()
    h = firwin(numtaps, cutoff, fs=sr, window="blackman")
    return fftconvolve(x, h, mode="full")[numtaps // 2: numtaps // 2 + len(x)]

def vad(x, sr=SR, win=0.025, hop=0.010, frac=0.35, hang=5):
    """Adaptive energy VAD: frames above p5 + frac*(p95-p5) of frame level, +/- hang frames; all active if range < 15 dB."""
    n, h = int(win * sr), int(hop * sr)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::h]
    db = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    lo, hi = np.percentile(db, [5, 95])
    act = db > lo + frac * (hi - lo) if hi - lo >= 15 else np.ones(len(db), bool)
    return np.convolve(act.astype(int), np.ones(2 * hang + 1, int), "same") > 0

def speech_rms(x, sr=SR):
    act = vad(x, sr)
    h = int(0.010 * sr)
    m = np.repeat(act, h)
    m = np.pad(m, (0, max(0, len(x) - len(m))), mode="edge")[: len(x)]
    v = x[m] if m.any() else x
    return float(np.sqrt((v ** 2).mean() + 1e-20))

def preprocess(x, sr, bandwidth=None, target_dbfs=-26.0):
    """Resample to 16 kHz, low-pass to a corpus-wide common bandwidth, trim leading/trailing
    non-speech, and normalise active-speech RMS to target_dbfs. Internal pauses are kept."""
    x = resample(x - x.mean(), sr)
    if bandwidth:
        x = lowpass_fir(x, bandwidth)
    act = np.flatnonzero(vad(x))
    if len(act):
        h = int(0.010 * SR)
        x = x[act[0] * h: min(len(x), (act[-1] + 1) * h + int(0.025 * SR))]
    g = 10 ** (target_dbfs / 20) / speech_rms(x)
    return x * g

def segment(x, seg_s=SEG_S, max_seg=20, min_speech=0.5):
    """Non-overlapping windows with at least min_speech active frames."""
    n = int(seg_s * SR)
    out = []
    for i in range(0, len(x) - n + 1, n):
        s = x[i: i + n]
        if vad(s).mean() >= min_speech:
            out.append(s)
    if len(out) > max_seg:
        out = [out[j] for j in np.linspace(0, len(out) - 1, max_seg).round().astype(int)]
    return np.array(out, dtype=np.float32).reshape(len(out), n)
