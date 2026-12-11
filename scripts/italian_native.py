"""Native (unplanted) audit of Italian PVS B1/B2 raw files (DECISIONS 2026-12-09 ~23:30), BEFORE any training.
Per-file features (sxa.native.features), aggregated per speaker (mean); class baselines as for MDVR; formats by class;
age/sex from the filename code (aggregates only); common-bandwidth decision. -> results/italian/native/*
Usage: PYTHONPATH=src python scripts/italian_native.py"""
import os, re, json, numpy as np, pandas as pd
from multiprocessing import Pool
from sxa import italian, native
OUT = "results/italian/native"; os.makedirs(OUT, exist_ok=True)
pat = re.compile(r"^[A-Z]+\d([A-Za-z _]{8,9})(\d{2})([A-Za-z])(\d+)\.wav$")

# "age" below is the 2-digit filename field: NOT verified as age (values suggest a birth year); reported only as such.
def feat(r):
    d = native.features(r["path"]); m = pat.match(os.path.basename(r["path"]))
    return dict(speaker=r["speaker"], y=r["y"], task=r["task"], age=int(m[2]) if m else np.nan, sex=m[3].upper() if m else None, **d)

if __name__ == "__main__":
    rows = italian.index()
    with Pool(6) as p: df = pd.DataFrame(p.map(feat, rows))
    num = [c for c in df.columns if c not in ("speaker", "y", "task", "sex", "subtype")]
    spk = df.groupby("speaker").agg({**{c: "mean" for c in num}, "y": "first", "sex": "first"}).reset_index()
    res = {g: native.baseline(spk, c) for g, c in native.GROUPS.items()}
    spk["sex_m"] = (spk.sex == "M").astype(float)
    res["filename_fields_only(2-digit field, sex letter)"] = native.baseline(spk, ["age", "sex_m"])
    res["n"] = {"speakers": int(spk.speaker.nunique()), "PD": int(spk.y.sum()), "HC": int((1 - spk.y).sum()), "files": len(df),
                "files_by_task_class": {f"{t}_{'PD' if y else 'HC'}": int(n) for (t, y), n in df.groupby(["task", "y"]).size().items()}}
    res["sample_rates_by_class"] = {("PD" if y else "HC"): {str(int(k)): int(v) for k, v in g.sr.value_counts().items()} for y, g in df.groupby("y")}
    res["subtypes_by_class"] = {("PD" if y else "HC"): {str(k): int(v) for k, v in g.subtype.value_counts().items()} for y, g in df.groupby("y")}
    res["filename_2digit_field_by_class(NOT verified as age)"] = {("PD" if y else "HC"): dict(mean=float(g.age.mean()), sd=float(g.age.std()), min=float(g.age.min()), max=float(g.age.max()), n=int(g.age.notna().sum())) for y, g in spk.groupby("y")}
    res["sex_by_class"] = {("PD" if y else "HC"): {str(k): int(v) for k, v in g.sex.value_counts().items()} for y, g in spk.groupby("y")}
    top = df.top_occupied.min(); bw = float(np.floor(top / 500) * 500)
    res["bandwidth_decision"] = dict(min_top_occupied_hz=float(top), min_bw999_hz=float(df.bw999.min()),
                            top_occupied_by_class_min={("PD" if y else "HC"): float(g.top_occupied.min()) for y, g in df.groupby("y")},
                            decision=(bw if bw < 8000 else None), rule="lowest per-file top_occupied rounded down to 500 Hz if < 8000 (plan section 2)")
    df.drop(columns=["speaker"]).groupby("y").describe(include="number").T.to_csv(f"{OUT}/native_by_class.csv")
    json.dump(res, open(f"{OUT}/native_baselines.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
