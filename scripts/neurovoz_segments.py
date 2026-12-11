"""NeuroVoz segments (DECISIONS 2026-12-10 "NeuroVoz replication"): each sentence file preprocessed exactly as MDVR
(sxa.audio.preprocess, bandwidth null), the files of a speaker concatenated in the fixed task order, then 5-s segments
(>= 50 % active), max 20 per speaker evenly spaced. Writes data/cache/neurovoz_segments.npz in the Corpus format and
results/neurovoz/segments_summary.json. Usage: PYTHONPATH=src python scripts/neurovoz_segments.py"""
import os, json, numpy as np
from sxa import audio, neurovoz
OUT = "data/cache/neurovoz_segments.npz"; MAX = 20
by = {}
for r in neurovoz.index():
    x, sr = audio.load_raw(r["path"])
    by.setdefault(r["speaker"], dict(y=r["y"], parts=[], sr=[]))
    by[r["speaker"]]["parts"].append(audio.preprocess(x, sr, None)); by[r["speaker"]]["sr"].append(sr)
segs, spk, y, nsr, info = [], [], [], [], {}
for s in sorted(by):
    S = audio.segment(np.concatenate(by[s]["parts"]), max_seg=MAX)
    info[s] = len(S)
    if len(S):
        segs.append(S); spk += [s] * len(S); y += [by[s]["y"]] * len(S); nsr.append(max(by[s]["sr"]))
np.savez(OUT, segs=np.concatenate(segs).astype(np.float32), spk=np.array(spk), y=np.array(y), native_sr=np.array(nsr))
os.makedirs("results/neurovoz", exist_ok=True)
summ = dict(speakers=len([s for s in info if info[s]]), dropped_no_segments=len([s for s in info if not info[s]]), segments=int(len(spk)),
            per_speaker_min=int(min(v for v in info.values() if v)), per_speaker_max=int(max(info.values())),
            PD_speakers=int(sum(by[s]["y"] for s in info if info[s])), HC_speakers=int(sum(1 - by[s]["y"] for s in info if info[s])),
            dropped_by_class={k: int(sum(1 for s in info if not info[s] and by[s]["y"] == v)) for k, v in (("PD", 1), ("HC", 0))})
json.dump(summ, open("results/neurovoz/segments_summary.json", "w"), indent=1); print(summ)
