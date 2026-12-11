"""Synthetic MDVR-like files for SMOKE TESTS ONLY (never in results)."""
import sys, os, numpy as np, soundfile as sf
out = sys.argv[1]; os.makedirs(out + "/ReadText", exist_ok=True); r = np.random.default_rng(0)
for i in range(12):
    pd = i < 6; sr = 44100; n = sr * 22; t = np.arange(n) / sr
    f0 = r.uniform(100, 220); x = sum(np.sin(2 * np.pi * f0 * k * t * (1 + .01 * np.sin(5 * t))) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * r.uniform(1.5, 3) * t) > -.4) * 1.0
    x = .05 * (x * env + r.normal(0, .3, n) * env) + r.normal(0, 1e-3, n)
    sf.write(f"{out}/ReadText/ID{i:02d}_{'pd' if pd else 'hc'}_2_0_0.wav", x, sr)
