"""Counts from the MDVR-KCL segment cache (data/cache/mdvr_segments.npz, gitignored) -> results/mdvr_segments_summary.json.
Only aggregate counts are written, so the paper assets can be regenerated from a clean checkout."""
import json, numpy as np
seg = np.load("data/cache/mdvr_segments.npz"); spk = seg["spk"].astype(str); y = seg["y"].astype(int)
lab = {s: int(y[spk == s][0]) for s in set(spk)}
out = dict(speakers=len(lab), PD_speakers=sum(lab.values()), HC_speakers=len(lab) - sum(lab.values()), segments=int(len(spk)),
           source="data/cache/mdvr_segments.npz")
json.dump(out, open("results/mdvr_segments_summary.json", "w"), indent=1); print(out)
