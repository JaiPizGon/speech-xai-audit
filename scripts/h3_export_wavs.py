"""Write planted 5-s segments as float32 WAV for DisVoice (DECISIONS 2026-12-09 ~10:00). Main venv.
Usage: python scripts/h3_export_wavs.py configs/rep_hubert.yaml data/h3/wav"""
import os, sys, yaml, numpy as np, soundfile as sf
sys.path.insert(0, "src")
from sxa.pilot import Corpus, key
from sxa.phase2 import conditions
cfg = yaml.safe_load(open(sys.argv[1])); root = sys.argv[2]; c = Corpus(cfg)
for art, dose in [(None, None)] + conditions(cfg):
    k = key(art, dose); d = f"{root}/{k}"; os.makedirs(d, exist_ok=True)
    if len(os.listdir(d)) == len(c.segs):
        continue
    x, _ = c.planted(art, dose)
    for i, s in enumerate(x):
        sf.write(f"{d}/{k}__{i:04d}.wav", s.astype(np.float32), 16000, subtype="FLOAT")
    print(k, len(x), flush=True)
