"""Native (unplanted) audit of the NeuroVoz sentence files (DECISIONS 2026-12-10 "NeuroVoz replication"), BEFORE any training.
Per-file features (sxa.native.features), aggregated per speaker; class baselines as for MDVR and Italian PVS; formats by
class; age/sex by class from the metadata (aggregates only; speakers without a metadata row are counted as missing);
common-bandwidth decision by the plan's rule. -> results/neurovoz/native/*
Usage: PYTHONPATH=src python scripts/neurovoz_native.py"""
import os, json, numpy as np, pandas as pd
from multiprocessing import Pool
from sxa import neurovoz, native
OUT = "results/neurovoz/native"; os.makedirs(OUT, exist_ok=True)

def feat(r):
    return dict(speaker=r["speaker"], y=r["y"], task=r["task"], **native.features(r["path"]))

def demographics():
    out = {}
    for g in ("pd", "hc"):
        m = pd.read_csv(f"{neurovoz.ROOT}/metadata/metadata_{g}.csv")
        m["speaker"] = m["Audio"].astype(str).map(os.path.basename).str.extract(r"^(HC|PD)_.+_(\d+)\.wav$").apply(lambda r: f"NV-{r[0]}{r[1]}", axis=1)
        out[g.upper()] = m.groupby("speaker").agg(age=("Age", "first"), sex=("Sex", "first")).reset_index()
    return pd.concat(out.values())

if __name__ == "__main__":
    rows = neurovoz.index()
    with Pool(3) as p: df = pd.DataFrame(p.map(feat, rows))
    num = [c for c in df.columns if c not in ("speaker", "y", "task", "subtype")]
    spk = df.groupby("speaker").agg({**{c: "mean" for c in num}, "y": "first"}).reset_index()
    res = {g: native.baseline(spk, c) for g, c in native.GROUPS.items()}
    dm = demographics(); spk = spk.merge(dm, on="speaker", how="left")
    spk["age"] = pd.to_numeric(spk.age, errors="coerce"); spk["sex_m"] = pd.to_numeric(spk.sex, errors="coerce")       # metadata codes sex as 0/1 (meaning of the code not documented in the copy)
    have = spk.dropna(subset=["age"])
    res["demographics_only(age, sex)"] = native.baseline(have, ["age", "sex_m"])
    res["age_by_class"] = {("PD" if y else "HC"): dict(mean=float(g.age.mean()), sd=float(g.age.std()), min=float(g.age.min()), max=float(g.age.max()), n=int(g.age.notna().sum())) for y, g in spk.groupby("y")}
    res["sex_by_class"] = {("PD" if y else "HC"): {str(k): int(v) for k, v in g.sex.astype(str).value_counts().items()} for y, g in spk.groupby("y")}
    res["n"] = {"speakers": int(spk.speaker.nunique()), "PD": int(spk.y.sum()), "HC": int((1 - spk.y).sum()), "files": len(df),
                "speakers_without_metadata": int(spk.age.isna().sum()),
                "files_by_task_class": {f"{t}_{'PD' if y else 'HC'}": int(n) for (t, y), n in df.groupby(["task", "y"]).size().items()}}
    res["sample_rates_by_class"] = {("PD" if y else "HC"): {str(int(k)): int(v) for k, v in g.sr.value_counts().items()} for y, g in df.groupby("y")}
    res["subtypes_by_class"] = {("PD" if y else "HC"): {str(k): int(v) for k, v in g.subtype.value_counts().items()} for y, g in df.groupby("y")}
    top = df.top_occupied.min(); bw = float(np.floor(top / 500) * 500)
    res["bandwidth_decision"] = dict(min_top_occupied_hz=float(top), min_bw999_hz=float(df.bw999.min()),
                            top_occupied_by_class_min={("PD" if y else "HC"): float(g.top_occupied.min()) for y, g in df.groupby("y")},
                            rule_value=(bw if bw < 8000 else None), rule="lowest per-file top_occupied rounded down to 500 Hz if < 8000 (plan section 2)")
    df.drop(columns=["speaker"]).groupby("y").describe(include="number").T.to_csv(f"{OUT}/native_by_class.csv")
    json.dump(res, open(f"{OUT}/native_baselines.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
