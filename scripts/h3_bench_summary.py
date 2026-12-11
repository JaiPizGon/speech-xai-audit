"""H3 benchmark summary (DECISIONS 2026-12-09 ~11:00): clean speaker AUROC, reliance (point, one-sided 95% LB, 95% CI),
seconds per job, DisVoice failure counts, and the fixed gate (mean clean AUROC of the 2 nulls >= 0.70).
Usage: PYTHONPATH=src python scripts/h3_bench_summary.py FAMILY [FAMILY ...] -> results/h3/bench_summary.{csv,txt}"""
import sys, json, glob, numpy as np, pandas as pd, yaml
from sxa import stats
from sxa.pilot import Corpus, key
from sxa.analyse_phase2 import meta_scores, reliance

GATE = 0.70
rows = []
for fam in sys.argv[1:]:
    cfg = yaml.safe_load(open(f"configs/h3_bench_{fam}.yaml")); c = Corpus(cfg)
    for p in sorted(glob.glob(f"results/h3/bench_{fam}/runs/*.npz")):
        m, sc = meta_scores(p); spec = m["spec"]
        r = dict(family=fam, run=m["name"], seconds=round(m["seconds"], 1), clean_auroc=stats.speaker_auroc(sc["clean"], c.label),
                 disvoice_failed=json.dumps(m["disvoice_failed"]))
        for k in [k for k in sc if k != "clean"]:                   # nulls: native reliance on each artifact key
            if spec and k != key(spec["art"], spec["dose"]):
                continue
            rel, lb, lo, hi = reliance(sc, k, c.label, spec["linked"] if spec else "PD")
            r.update({f"reliance|{k}": rel, f"reliance_lb|{k}": lb, f"reliance_ci|{k}": f"[{lo:.3f}, {hi:.3f}]"})
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv("results/h3/bench_summary.csv", index=False)
lines = [df.to_string(index=False), ""]
for fam, g in df.groupby("family"):
    nul = g[g.run.str.contains("null")]["clean_auroc"]
    lines.append(f"{fam}: mean clean AUROC over {len(nul)} benchmark nulls = {nul.mean():.3f} -> "
                 f"{'PASS' if len(nul) == 2 and nul.mean() >= GATE else 'FAIL'} (gate >= {GATE}, n nulls must be 2)")
open("results/h3/bench_summary.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
