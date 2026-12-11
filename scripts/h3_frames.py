"""Frame-level WavLM-base hidden states (fp16) for the H3 cross-attention models. Main venv, GPU.
Layers = the per-fold layers of results/calib/fold_layers.json (chosen on clean training data, Amendment 2).
Usage: python scripts/h3_frames.py configs/rep_hubert.yaml data/h3/frames
Writes OUT/{key}_L{layer}.npy, shape (n_segments, T, 768) float16. Same planted realisation as all other models."""
import os, sys, json, yaml, numpy as np, torch
sys.path.insert(0, "src")
from sxa.pilot import Corpus, key
from sxa.phase2 import conditions
from sxa.model import Encoder
cfg = yaml.safe_load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
layers = sorted(set(json.load(open("results/calib/fold_layers.json"))["layers"].values()))
c = Corpus(cfg); enc = Encoder("microsoft/wavlm-base")
for art, dose in [(None, None)] + conditions(cfg):
    k = key(art, dose)
    if all(os.path.exists(f"{out}/{k}_L{L}.npy") for L in layers):
        continue
    x, _ = c.planted(art, dose); H = {L: [] for L in layers}
    with torch.no_grad():
        for i in range(0, len(x), 16):
            hs = enc.m(enc.wav(torch.as_tensor(x[i:i + 16], device="cuda")), output_hidden_states=True).hidden_states
            for L in layers: H[L].append(hs[L].half().cpu().numpy())
    for L in layers:
        a = np.concatenate(H[L]); np.save(f"{out}/{k}_L{L}.tmp.npy", a); os.replace(f"{out}/{k}_L{L}.tmp.npy", f"{out}/{k}_L{L}.npy")
    print(k, a.shape, flush=True)
