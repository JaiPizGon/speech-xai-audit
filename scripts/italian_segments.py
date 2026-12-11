"""Italian PVS segments (DECISIONS 2026-12-09 ~23:30 and 2026-12-10 00:00): each B1/B2 file preprocessed exactly as MDVR
(sxa.audio.preprocess, bandwidth null), 5 s segments (>= 50 % active) per file, pooled per speaker, max 20 per speaker
evenly spaced. Writes data/cache/italian_segments.npz in the Corpus format. Usage: PYTHONPATH=src python scripts/italian_segments.py"""
import os, json, numpy as np
from sxa import audio, italian
OUT = "data/cache/italian_segments.npz"; MAX = 20
rows = italian.index(); by = {}
for r in rows:
    x, sr = audio.load_raw(r["path"])
    s = audio.segment(audio.preprocess(x, sr, None), max_seg=MAX)
    by.setdefault(r["speaker"], dict(y=r["y"], segs=[], sr=[]))
    by[r["speaker"]]["segs"].append(s); by[r["speaker"]]["sr"].append(sr)
segs, spk, y, nsr, info = [], [], [], [], {}
for s in sorted(by):
    S = np.concatenate([a for a in by[s]["segs"] if len(a)]) if any(len(a) for a in by[s]["segs"]) else np.zeros((0, 80000), np.float32)
    if len(S) > MAX:
        S = S[np.linspace(0, len(S) - 1, MAX).round().astype(int)]
    info[s] = len(S)
    if len(S):
        segs.append(S); spk += [s] * len(S); y += [by[s]["y"]] * len(S); nsr.append(max(by[s]["sr"]))
np.savez(OUT, segs=np.concatenate(segs).astype(np.float32), spk=np.array(spk), y=np.array(y), native_sr=np.array(nsr))
os.makedirs("results/italian", exist_ok=True)
summ = dict(speakers=len([s for s in info if info[s]]), dropped_no_segments=[s for s in info if not info[s]], segments=int(len(spk)),
            per_speaker_min=int(min(v for v in info.values() if v)), per_speaker_max=int(max(info.values())),
            PD_speakers=int(sum(by[s]["y"] for s in info if info[s])), HC_speakers=int(sum(1 - by[s]["y"] for s in info if info[s])))
json.dump(summ, open("results/italian/segments_summary.json", "w"), indent=1); print(summ)
